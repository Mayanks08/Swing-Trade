"""Review-request regression suite for iteration 8 — async Fresh Scan job contract.

Post-deployment 504 fix verification. POST /api/scan/run is now ASYNCHRONOUS:
it must return {job_id, state, status:'SCAN IN PROGRESS', fresh:true} in <2s
(the 504 gateway-timeout fix), and the heavy scan runs as a background job
polled via GET /api/scan/job/{job_id} until a terminal state
(COMPLETED / FAILED / DATA_FRESHNESS_FAILED).

Environment is SIMULATED/DEMO (Groww quota exhausted) — EXPECTED. The scan is
expected to end in DATA_FRESHNESS_FAILED with dashboard RED and 0 executables.
The regressions to catch: any HTTP 500, any 'Request failed'/'ValueError'
string, /scan/run blocking for many seconds, or the job never reaching a
terminal state.
"""
import os
import time

import pytest
import requests

BASE_URL = os.environ.get("EXPO_PUBLIC_BACKEND_URL", "http://localhost:8001").rstrip("/")
STD_EMAIL = "test@swing.os"
STD_PASSWORD = "Password123!"
TERMINAL = ("COMPLETED", "FAILED", "DATA_FRESHNESS_FAILED")


def _clean(body: str):
    assert "ValueError" not in body, "raw ValueError leaked in response body"
    assert "Request failed" not in body, "'Request failed' generic string in response"
    assert "Internal Server Error" not in body, "unhandled 500 body in response"


@pytest.fixture(scope="module")
def auth_client():
    s = requests.Session()
    s.headers["Content-Type"] = "application/json"
    r = s.post(f"{BASE_URL}/api/auth/login", json={"email": STD_EMAIL, "password": STD_PASSWORD}, timeout=20)
    assert r.status_code == 200, f"login failed: {r.status_code} {r.text[:200]}"
    tok = r.json().get("token") or r.json().get("access_token")
    assert tok, "no token in login response"
    s.headers["Authorization"] = f"Bearer {tok}"
    return s


def _poll_terminal(client, job_id, timeout_s=240):
    """Poll /api/scan/job/{id} until terminal state; return final job dict."""
    seen_phases = set()
    deadline = time.time() + timeout_s
    j = {}
    while time.time() < deadline:
        r = client.get(f"{BASE_URL}/api/scan/job/{job_id}", timeout=30)
        assert r.status_code == 200, f"scan/job -> {r.status_code}: {r.text[:200]}"
        _clean(r.text)
        j = r.json()
        # contract fields on every poll
        for key in ("state", "phase", "progress", "status"):
            assert key in j, f"missing '{key}' in job payload: {j}"
        seen_phases.add(j.get("phase"))
        if j["state"] in TERMINAL:
            j["_seen_phases"] = seen_phases
            return j
        time.sleep(1.5)
    pytest.fail(f"scan job {job_id} never reached terminal state; last={j}")


# ----------------------- async contract: fast return -----------------------

class TestScanRunAsync:
    def test_scan_run_returns_under_2s_with_job_contract(self, auth_client):
        t0 = time.time()
        r = auth_client.post(f"{BASE_URL}/api/scan/run", json={}, timeout=30)
        elapsed = time.time() - t0
        assert r.status_code == 200, f"scan/run -> {r.status_code}: {r.text[:300]}"
        _clean(r.text)
        assert elapsed < 2.0, f"/api/scan/run blocked for {elapsed:.2f}s — gateway-timeout regression (504 risk)"
        body = r.json()
        assert body.get("job_id"), f"no job_id: {body}"
        assert body.get("state") in ("QUEUED", "RUNNING"), f"unexpected state: {body}"
        assert body.get("status") == "SCAN IN PROGRESS", body
        assert body.get("fresh") is True, body
        # finish the job so the suite leaves a clean state
        j = _poll_terminal(auth_client, body["job_id"])
        assert j["state"] in ("COMPLETED", "DATA_FRESHNESS_FAILED"), j

    def test_single_flight_concurrent_taps_reuse_job(self, auth_client):
        r1 = auth_client.post(f"{BASE_URL}/api/scan/run", json={}, timeout=30)
        assert r1.status_code == 200, r1.text[:300]
        j1 = r1.json()
        # second rapid tap while the first scan is (likely) in flight
        r2 = auth_client.post(f"{BASE_URL}/api/scan/run", json={}, timeout=30)
        assert r2.status_code == 200, r2.text[:300]
        _clean(r2.text)
        j2 = r2.json()
        # If first job is still in flight, the second tap MUST reuse it
        probe = auth_client.get(f"{BASE_URL}/api/scan/job/{j1['job_id']}", timeout=30).json()
        if probe["state"] not in TERMINAL:
            assert j2["job_id"] == j1["job_id"], (
                f"single-flight violated: in-flight job {j1['job_id']} but second tap returned {j2['job_id']}"
            )
        # drain to terminal for clean state
        j = _poll_terminal(auth_client, j1["job_id"])
        assert j["state"] in ("COMPLETED", "DATA_FRESHNESS_FAILED"), j

    def test_job_poll_transitions_and_labels(self, auth_client):
        r = auth_client.post(f"{BASE_URL}/api/scan/run", json={}, timeout=30)
        assert r.status_code == 200, r.text[:300]
        job_id = r.json()["job_id"]
        j = _poll_terminal(auth_client, job_id)
        # SIMULATED env expectation
        assert j["state"] == "DATA_FRESHNESS_FAILED", f"SIMULATED env must end DATA_FRESHNESS_FAILED, got {j['state']}: {j.get('error')}"
        assert j["status"] == "DATA FRESHNESS FAILED", j
        assert j["progress"] == 100, j
        assert j.get("finished_at"), j
        assert j.get("result_created_at"), f"job must publish result_created_at: {j}"
        # progress should have moved through the pipeline phases
        phases = j.get("_seen_phases", set())
        assert any("FETCH" in str(p) or "RUNNING" in str(p) or "FINAL" in str(p) for p in phases), phases

    def test_unknown_job_id_404_json(self, auth_client):
        r = auth_client.get(f"{BASE_URL}/api/scan/job/unknown-job-zzz", timeout=20)
        assert r.status_code == 404, f"expected 404, got {r.status_code}: {r.text[:200]}"
        _clean(r.text)
        body = r.json()
        assert body.get("detail"), f"404 must carry JSON detail: {body}"


# ----------------------- post-scan published state -------------------------

class TestPostScanState:
    def test_setups_top_reflects_fresh_scan(self, auth_client):
        r = auth_client.get(f"{BASE_URL}/api/setups/top", timeout=30)
        assert r.status_code == 200, r.text[:300]
        _clean(r.text)
        body = r.json()
        assert body.get("created_at"), f"missing created_at: {list(body)}"
        summary = body.get("summary") or {}
        assert summary.get("final") == 0, f"SIMULATED invariant summary.final==0: {summary}"
        dash = body.get("dashboard") or {}
        assert dash.get("status") == "RED", f"SIMULATED invariant dashboard RED: {dash}"
        feed = body.get("data_feed") or {}
        assert feed.get("simulated") is True, f"SIMULATED invariant data_feed.simulated: {feed}"


# ----------------------- regression endpoints ------------------------------

class TestRegressionEndpoints:
    @pytest.mark.parametrize("path", [
        "/api/system/health",
        "/api/setups",
        "/api/setups/monitoring",
        "/api/scan/status",
    ])
    def test_endpoints_200(self, auth_client, path):
        r = auth_client.get(f"{BASE_URL}{path}", timeout=60)
        assert r.status_code == 200, f"{path} returned {r.status_code}: {r.text[:300]}"
        _clean(r.text)
