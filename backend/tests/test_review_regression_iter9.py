"""Iteration 9 review: production ragged-panel ValueError fix verification.

Covers, against the LIVE public URL:
- POST /api/scan/run returns a job_id in <2s
- Poll /api/scan/job/{id} to a terminal state; SIMULATED env must end
  DATA_FRESHNESS_FAILED with an exact reason (no 'ValueError', no
  'inhomogeneous', no raw stack text anywhere)
- /api/setups/top after the scan: scanned == universe count, summary ints,
  dashboard RED, final == 0
- Running the scan twice: both reach terminal states and /setups/top
  created_at advances (genuine fresh scans, not cached)
- Regression endpoints: /api/system/health, /api/market/regime,
  /api/market/sectors, /api/scan/status, /api/setups, /api/setups/monitoring
  -> HTTP 200 with well-formed bodies
- POST /api/stocks/analyze for RELIANCE and KSB -> HTTP 200 with a valid
  verdict and a precise blocker (SIMULATED -> data-verification blocker)

NOTE: SIMULATED/DEMO mode is EXPECTED here (Groww quota exhausted). RED
dashboard and 0 executables are the CORRECT state, not a bug.
"""

import os
import time

import pytest
import requests

BASE_URL = os.environ["EXPO_PUBLIC_BACKEND_URL"].rstrip("/")

# Strings that must NEVER appear in any response (the production crash).
FORBIDDEN = ["inhomogeneous", "setting an array element", "ValueError", "Traceback"]


@pytest.fixture(scope="module")
def client():
    s = requests.Session()
    s.headers.update({"Content-Type": "application/json"})
    r = s.post(f"{BASE_URL}/api/auth/login",
               json={"email": "test@swing.os", "password": "Password123!"})
    assert r.status_code == 200, f"login failed: {r.status_code} {r.text[:200]}"
    s.headers.update({"Authorization": f"Bearer {r.json()['access_token']}"})
    return s


def _assert_clean(body: str, where: str):
    for bad in FORBIDDEN:
        assert bad not in body, f"forbidden text '{bad}' found in {where}: {body[:300]}"


def _run_scan_to_terminal(client):
    """Start a fresh scan and poll to terminal. Returns final job payload."""
    t0 = time.time()
    r = client.post(f"{BASE_URL}/api/scan/run")
    elapsed = time.time() - t0
    assert r.status_code == 200, f"scan/run {r.status_code}: {r.text[:200]}"
    assert elapsed < 2.0, f"scan/run blocked {elapsed:.2f}s (must be <2s)"
    job = r.json()
    assert job["job_id"] and job["fresh"] is True
    _assert_clean(r.text, "scan/run response")

    jid = job["job_id"]
    phases = set()
    for _ in range(150):  # up to 5 min
        time.sleep(2)
        pr = client.get(f"{BASE_URL}/api/scan/job/{jid}")
        assert pr.status_code == 200, f"job poll {pr.status_code}"
        _assert_clean(pr.text, "job poll response")
        pj = pr.json()
        phases.add(pj.get("phase"))
        if pj["state"] in ("COMPLETED", "FAILED", "DATA_FRESHNESS_FAILED"):
            return pj
    pytest.fail("scan job never reached a terminal state within 5 minutes")


class TestFreshScanFlow:
    def test_scan_reaches_terminal_cleanly(self, client):
        job = _run_scan_to_terminal(client)
        # SIMULATED env -> freshness firewall -> DATA_FRESHNESS_FAILED (expected)
        assert job["state"] == "DATA_FRESHNESS_FAILED", f"unexpected terminal: {job}"
        assert job["status"] == "DATA FRESHNESS FAILED"
        assert job["progress"] == 100 and job["finished_at"]
        assert job["error"], "expected an exact freshness reason"
        _assert_clean(str(job["error"]), "job error reason")

    def test_setups_top_reflects_completed_scan(self, client):
        r = client.get(f"{BASE_URL}/api/setups/top")
        assert r.status_code == 200
        _assert_clean(r.text, "setups/top")
        d = r.json()
        s = d["summary"]
        for k in ("universe", "scanned", "quality_filtered", "rejected", "final"):
            assert isinstance(s.get(k), int), f"summary.{k} missing/not int: {s}"
        assert s["scanned"] == s["universe"] == 54, f"scanned mismatch: {s}"
        assert s["final"] == 0
        assert d["dashboard"]["status"] == "RED", d["dashboard"]
        assert d["data_feed"]["simulated"] is True
        assert d["created_at"]

    def test_second_scan_advances_timestamp(self, client):
        r1 = client.get(f"{BASE_URL}/api/setups/top")
        ts1 = r1.json()["created_at"]
        job = _run_scan_to_terminal(client)
        assert job["state"] in ("COMPLETED", "DATA_FRESHNESS_FAILED"), job
        r2 = client.get(f"{BASE_URL}/api/setups/top")
        ts2 = r2.json()["created_at"]
        assert ts2 and ts2 > ts1, f"timestamp did not advance: {ts1} -> {ts2}"


class TestRegressionEndpoints:
    @pytest.mark.parametrize("path,keys", [
        ("/api/system/health", None),
        ("/api/market/regime", ["regime"]),
        ("/api/market/sectors", ["sectors"]),
        ("/api/scan/status", None),
        ("/api/setups", ["candidates", "monitoring", "filtered"]),
        ("/api/setups/monitoring", ["monitoring"]),
    ])
    def test_endpoint_ok(self, client, path, keys):
        r = client.get(f"{BASE_URL}{path}")
        assert r.status_code == 200, f"{path} -> {r.status_code}: {r.text[:200]}"
        _assert_clean(r.text, path)
        if keys:
            body = r.json()
            for k in keys:
                assert k in body, f"{path} missing key '{k}'"


class TestAnalyzeStock:
    @pytest.mark.parametrize("symbol", ["RELIANCE", "KSB"])
    def test_analyze_verdict_and_blocker(self, client, symbol):
        r = client.post(f"{BASE_URL}/api/stocks/analyze", json={"symbol": symbol})
        assert r.status_code == 200, f"analyze {symbol} -> {r.status_code}"
        _assert_clean(r.text, f"analyze {symbol}")
        res = r.json()["result"]
        assert res["symbol"] == symbol
        assert res["verdict"] in ("EXECUTABLE", "MONITORING", "REJECTED",
                                  "NO TRADE", "DATA VERIFICATION FAILED")
        # SIMULATED env -> must be a precise data-verification blocker
        assert res["verdict"] == "DATA VERIFICATION FAILED"
        assert res["blocker"] and "not verified" in res["blocker"].lower(), res["blocker"]
