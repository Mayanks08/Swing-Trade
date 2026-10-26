"""Iter10 live-URL regression tests: MongoDB-backed scan-job registry +
shared latest-scan snapshot (production 'Scan job not found' fix).

Covers (against the PUBLIC preview URL, i.e. through the ingress):
- POST /api/scan/run returns job_id in <2s and job is persisted in MongoDB
- Immediate + repeated polling of GET /api/scan/job/{id} NEVER returns 404
  (cross-process durability regression: zero 'Scan job not found')
- Job reaches a terminal state; SIMULATED env => DATA_FRESHNESS_FAILED w/ reason
- Single-flight: a second POST /api/scan/run in flight returns the SAME job_id;
  after terminal, a new POST returns a NEW job_id
- Shared snapshot: /api/setups/top, /api/setups, /api/setups/monitoring,
  /api/market/regime, /api/market/sectors, /api/scan/status, /api/system/health
  all 200 with the SAME completed-scan data
- Regression: no 'ValueError'/'inhomogeneous'/'Request failed'/'Traceback'
  anywhere in response bodies
"""

import os
import sys
import time

import pytest
import requests

BASE_URL = os.environ.get("EXPO_PUBLIC_BACKEND_URL", "").rstrip("/")
if not BASE_URL:
    pytest.exit("EXPO_PUBLIC_BACKEND_URL not set")

TERMINAL = {"COMPLETED", "FAILED", "DATA_FRESHNESS_FAILED"}
FORBIDDEN = ["ValueError", "inhomogeneous", "Request failed", "Traceback", "Scan job not found"]

# direct DB access via sync pymongo to verify cross-process persistence
# (Motor binds to the first event loop it sees, which breaks under pytest-xdist)
from pymongo import MongoClient  # noqa: E402
from dotenv import dotenv_values  # noqa: E402

_MONGO_URL = dotenv_values(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")).get("MONGO_URL")
_DB_NAME = dotenv_values(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")).get("DB_NAME")
_MDB = MongoClient(_MONGO_URL)[_DB_NAME]


@pytest.fixture(scope="module")
def session():
    s = requests.Session()
    s.headers.update({"Content-Type": "application/json"})
    return s


@pytest.fixture(scope="module")
def auth(session):
    r = session.post(f"{BASE_URL}/api/auth/login",
                     json={"email": "test@swing.os", "password": "Password123!"})
    assert r.status_code == 200, f"login failed: {r.status_code} {r.text[:200]}"
    token = r.json().get("token") or r.json().get("access_token")
    assert token
    session.headers.update({"Authorization": f"Bearer {token}"})
    return session


@pytest.fixture(scope="module")
def completed_scan(auth):
    """Run one full scan to terminal, hammering the job endpoint from the very
    first moment to prove the job is findable on EVERY poll (never 404)."""
    t0 = time.time()
    r = auth.post(f"{BASE_URL}/api/scan/run", json={})
    elapsed = time.time() - t0
    assert r.status_code == 200, f"scan/run: {r.status_code} {r.text[:300]}"
    body = r.json()
    for f in FORBIDDEN:
        assert f not in r.text, f"forbidden text in scan/run body: {f}"
    job_id = body["job_id"]
    assert elapsed < 2.0, f"scan/run too slow: {elapsed:.2f}s"

    # immediately + repeatedly poll; record every status code
    polls, saw_404 = [], 0
    deadline = time.time() + 120
    job = None
    while time.time() < deadline:
        p = auth.get(f"{BASE_URL}/api/scan/job/{job_id}")
        polls.append(p.status_code)
        if p.status_code == 404:
            saw_404 += 1
        else:
            j = p.json()
            if j.get("state") in TERMINAL:
                job = j
                break
        time.sleep(0.3)
    assert saw_404 == 0, f"job disappeared on {saw_404} polls (Scan job not found regression)"
    assert all(c == 200 for c in polls), f"non-200 polls: {sorted(set(polls))}"
    assert job is not None, f"scan did not reach terminal in 120s ({len(polls)} polls)"
    return {"job_id": job_id, "job": job, "polls": len(polls), "post_elapsed": elapsed}


class TestScanJobDurability:
    """Production regression: job must be findable on every poll."""

    def test_job_persisted_in_mongodb(self, completed_scan):
        """Job doc readable straight from Mongo — a DIFFERENT process with no
        in-memory state can serve the poll (this was the 404 root cause)."""
        doc = _MDB.scan_jobs.find_one({"job_id": completed_scan["job_id"]})
        assert doc is not None, "job doc missing in MongoDB"
        assert doc["state"] in TERMINAL
        assert doc["finished_at"], "terminal job must have finished_at"
        assert "active_flag" not in doc, "active_flag must be released at terminal state"

    def test_terminal_state_and_reason(self, completed_scan):
        job = completed_scan["job"]
        assert job["state"] in TERMINAL
        assert job["progress"] == 100
        # SIMULATED preview env (Groww quota exhausted): freshness failure is EXPECTED
        assert job["state"] == "DATA_FRESHNESS_FAILED"
        assert job.get("error"), "freshness failure must carry an exact reason"
        for f in FORBIDDEN:
            assert f not in str(job), f"forbidden text in job payload: {f}"

    def test_job_still_readable_after_terminal(self, auth, completed_scan):
        r = auth.get(f"{BASE_URL}/api/scan/job/{completed_scan['job_id']}")
        assert r.status_code == 200
        assert r.json()["state"] in TERMINAL

    def test_shared_snapshot_persisted_in_mongodb(self, completed_scan):
        doc = _MDB.scan_state.find_one({"_id": "latest"})
        assert doc is not None, "shared latest-scan snapshot missing in MongoDB"
        assert doc["created_at"] == completed_scan["job"]["result_created_at"]

    def test_new_scan_after_terminal_gets_new_job_id(self, auth, completed_scan):
        r = auth.post(f"{BASE_URL}/api/scan/run", json={})
        assert r.status_code == 200
        new_id = r.json()["job_id"]
        assert new_id != completed_scan["job_id"], "new scan must create a NEW job_id"
        # let this second scan reach terminal so later consistency tests read it
        deadline = time.time() + 120
        while time.time() < deadline:
            j = auth.get(f"{BASE_URL}/api/scan/job/{new_id}").json()
            assert j.get("state") != "MISSING"
            if j.get("state") in TERMINAL:
                break
            time.sleep(0.5)
        else:
            pytest.fail("second scan did not reach terminal")


class TestSingleFlight:
    """Mongo unique partial index enforces one in-flight scan across processes."""

    def test_second_post_while_in_flight_returns_same_job(self, auth):
        r1 = auth.post(f"{BASE_URL}/api/scan/run", json={})
        assert r1.status_code == 200
        jid1 = r1.json()["job_id"]
        # fire immediately while in flight (QUEUED/RUNNING)
        r2 = auth.post(f"{BASE_URL}/api/scan/run", json={})
        assert r2.status_code == 200
        assert r2.json()["job_id"] == jid1, "single-flight violated: duplicate scan started"
        # drain to terminal to leave the system clean
        deadline = time.time() + 120
        while time.time() < deadline:
            if auth.get(f"{BASE_URL}/api/scan/job/{jid1}").json().get("state") in TERMINAL:
                break
            time.sleep(0.5)

    def test_db_has_at_most_one_active_flag_index(self):
        """The unique partial index on active_flag=1 exists (cross-process guard)."""
        idx = _MDB.scan_jobs.index_information()
        assert any("active_flag" in str(v.get("key", "")) and v.get("unique") for v in idx.values()), \
            f"missing unique active_flag index: {list(idx)}"


class TestSharedSnapshotEndpoints:
    """All read endpoints serve the SAME Mongo-backed latest-scan snapshot."""

    def test_setups_top_reflects_completed_scan(self, session):
        r = session.get(f"{BASE_URL}/api/setups/top")
        assert r.status_code == 200
        d = r.json()
        assert d["created_at"], "no completed scan published"
        s = d["summary"]
        assert isinstance(s.get("scanned"), int) and s["scanned"] > 0
        assert s["scanned"] == s.get("universe"), "scanned must equal universe"
        assert d["dashboard"]["status"] == "RED"  # SIMULATED env => expected
        assert s.get("final") == 0
        for f in FORBIDDEN:
            assert f not in r.text

    def test_all_shared_read_endpoints_200(self, auth):
        top = auth.get(f"{BASE_URL}/api/setups/top").json()
        for ep in ["/api/setups", "/api/setups/monitoring", "/api/market/regime",
                   "/api/market/sectors", "/api/scan/status", "/api/system/health"]:
            r = auth.get(f"{BASE_URL}{ep}")
            assert r.status_code == 200, f"{ep}: {r.status_code} {r.text[:200]}"
            for f in FORBIDDEN:
                assert f not in r.text, f"{ep} contains forbidden text: {f}"
        # same shared data: scan/status created_at matches setups/top
        status = auth.get(f"{BASE_URL}/api/scan/status").json()
        assert status.get("created_at") == top["created_at"], \
            "scan/status not reading the shared snapshot"

    def test_unknown_job_id_returns_clean_404(self, auth):
        r = auth.get(f"{BASE_URL}/api/scan/job/does-not-exist-xyz")
        assert r.status_code == 404
        assert r.json()["detail"] == "Scan job not found"
