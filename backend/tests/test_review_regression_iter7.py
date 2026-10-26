"""Review-request regression suite for iteration 7.

Validates the KSB/ValueError root-cause fix via the LIVE HTTP API.
Covers:
  - POST /api/scan/run (Fresh Scan)         — must not 500, must be stable
  - POST /api/stocks/analyze (KSB / RELIANCE / low-liquidity / invalid)
  - Strict safe-mode invariants (SIMULATED => no executable, RED dashboard)
  - GET /api/system/health, /api/setups, /api/setups/monitoring,
    /api/setups/top, /api/provider/status, /api/stocks/{sym}/audit

The environment is in SIMULATED/DEMO mode (Groww quota exhausted) — that is
the EXPECTED state. The regression we must catch is any HTTP 500, any
response body carrying 'ValueError', or 'Request failed'.
"""
import json
import os
import re
import time

import pytest
import requests

BASE_URL = os.environ.get("EXPO_PUBLIC_BACKEND_URL", "http://localhost:8001").rstrip("/")
STD_EMAIL = "test@swing.os"
STD_PASSWORD = "Password123!"


def _no_valueerror(body: str):
    assert "ValueError" not in body, "raw ValueError leaked in response body"
    assert "Request failed" not in body, "'Request failed' generic string in response"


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


# ---------------------------- System health --------------------------------

class TestHealth:
    def test_system_health_200(self, auth_client):
        r = auth_client.get(f"{BASE_URL}/api/system/health", timeout=30)
        assert r.status_code == 200, r.text[:300]
        _no_valueerror(r.text)
        body = r.json()
        # Must expose universe/quality/data_feed shape
        text = json.dumps(body).lower()
        assert "data_feed" in text or "feed" in text
        assert "universe" in text


# ---------------------------- Provider status / strict safe mode -----------

class TestProviderStatus:
    def test_provider_status_simulated_no_executable(self, auth_client):
        r = auth_client.get(f"{BASE_URL}/api/provider/status", timeout=20)
        assert r.status_code == 200, r.text[:300]
        _no_valueerror(r.text)
        p = r.json()
        # Env is SIMULATED/DEMO per the review context
        assert p.get("executable_allowed") is False, p
        assert p.get("simulated") is True, p
        assert p.get("mode") in ("SIMULATED", "FAILURE"), p

    def test_setups_top_executable_zero(self, auth_client):
        r = auth_client.get(f"{BASE_URL}/api/setups/top", timeout=30)
        assert r.status_code == 200, r.text[:300]
        _no_valueerror(r.text)
        body = r.json()
        # Either no executable field or 0 executables in simulated mode
        execs = body.get("executable") or body.get("top") or body.get("setups") or []
        if isinstance(execs, list):
            assert len(execs) == 0, f"executable setups must be empty in SIMULATED, got {len(execs)}"
        # explicit flag if present
        if "executable_allowed" in body:
            assert body["executable_allowed"] is False


# ---------------------------- Fresh Scan -----------------------------------

class TestFreshScan:
    def _run(self, auth_client):
        # /api/scan/run is asynchronous: returns a job_id immediately; the full
        # scan runs in the background. Poll the job to a terminal state, then
        # read the published fresh result from /api/setups/top.
        r = auth_client.post(f"{BASE_URL}/api/scan/run", json={}, timeout=30)
        assert r.status_code == 200, f"scan returned {r.status_code}: {r.text[:300]}"
        _no_valueerror(r.text)
        job = r.json()
        jid = job.get("job_id")
        assert jid, f"no job_id in scan/run response: {job}"
        state = job.get("state")
        j = job
        deadline = time.time() + 240
        while time.time() < deadline:
            jr = auth_client.get(f"{BASE_URL}/api/scan/job/{jid}", timeout=30)
            assert jr.status_code == 200, f"scan/job -> {jr.status_code}"
            _no_valueerror(jr.text)
            j = jr.json()
            state = j.get("state")
            if state in ("COMPLETED", "FAILED", "DATA_FRESHNESS_FAILED"):
                break
            time.sleep(1.5)
        assert state in ("COMPLETED", "DATA_FRESHNESS_FAILED"), f"scan job did not finish: {j}"
        top = auth_client.get(f"{BASE_URL}/api/setups/top", timeout=60)
        assert top.status_code == 200
        return top.json()

    def test_scan_run_200_wellformed(self, auth_client):
        body = self._run(auth_client)
        # summary shape
        summary = body.get("summary") or {}
        for key in ("universe", "scanned", "quality_filtered", "validated",
                    "rejected", "qualified", "monitoring", "final"):
            assert key in summary, f"missing summary.{key}: {summary}"
        # SIMULATED invariants
        feed = body.get("data_feed") or {}
        assert feed.get("simulated") is True, feed
        assert summary["final"] == 0, summary
        dash = body.get("dashboard") or {}
        assert dash.get("status") == "RED", dash

    def test_scan_run_stable_twice_timestamp_advances(self, auth_client):
        b1 = self._run(auth_client)
        time.sleep(1.1)
        b2 = self._run(auth_client)
        ts1 = (b1.get("data_feed") or {}).get("timestamp") or b1.get("created_at")
        ts2 = (b2.get("data_feed") or {}).get("timestamp") or b2.get("created_at")
        assert ts1 and ts2 and ts2 >= ts1, f"timestamps did not advance: {ts1} vs {ts2}"


# ---------------------------- Analyze --------------------------------------

ANALYZE_URL = None  # resolved at test time


def _analyze(client, symbol):
    r = client.post(f"{BASE_URL}/api/stocks/analyze", json={"symbol": symbol}, timeout=60)
    return r


class TestAnalyze:
    VALID_VERDICTS = {"EXECUTABLE", "MONITORING", "REJECTED", "NO TRADE", "DATA VERIFICATION FAILED"}

    def _verdict(self, body):
        res = body.get("result") or body
        return (res.get("verdict") or body.get("verdict") or "").upper()

    def _blocker(self, body):
        res = body.get("result") or body
        return (res.get("blocker") or res.get("reason") or res.get("message") or body.get("blocker") or "")

    def test_analyze_ksb_no_valueerror(self, auth_client):
        """KSB was the production repro: must NOT leak ValueError nor 500."""
        r = _analyze(auth_client, "KSB")
        assert r.status_code == 200, f"KSB analyze returned {r.status_code}: {r.text[:300]}"
        _no_valueerror(r.text)
        body = r.json()
        verdict = self._verdict(body)
        assert verdict == "DATA VERIFICATION FAILED", f"KSB verdict={verdict!r} body-preview={json.dumps(body)[:400]}"
        blocker = self._blocker(body)
        assert blocker, "KSB blocker/reason must be a precise human-readable string"
        assert "ValueError" not in blocker, blocker

    def test_analyze_reliance(self, auth_client):
        r = _analyze(auth_client, "RELIANCE")
        assert r.status_code == 200, r.text[:300]
        _no_valueerror(r.text)
        body = r.json()
        verdict = self._verdict(body)
        assert verdict in self.VALID_VERDICTS, f"invalid verdict {verdict!r}"
        # In SIMULATED mode the expected verdict is DATA VERIFICATION FAILED
        assert verdict == "DATA VERIFICATION FAILED", verdict

    def test_analyze_low_liquidity_symbol(self, auth_client):
        # pick a low-liquidity NSE name (any uncommon symbol works for the regression)
        r = _analyze(auth_client, "RITES")
        assert r.status_code == 200, r.text[:300]
        _no_valueerror(r.text)
        body = r.json()
        verdict = self._verdict(body)
        assert verdict in self.VALID_VERDICTS, f"invalid verdict {verdict!r}"

    def test_analyze_invalid_symbol(self, auth_client):
        r = _analyze(auth_client, "ZZZZZZ")
        assert r.status_code == 200, r.text[:300]
        _no_valueerror(r.text)
        body = r.json()
        verdict = self._verdict(body)
        assert verdict == "DATA VERIFICATION FAILED", verdict
        blocker = self._blocker(body)
        # Must point at invalid NSE/BSE symbol
        assert re.search(r"valid NSE|valid BSE|equity symbol|not a valid", blocker, re.I), f"blocker={blocker!r}"
        # audit should be null when symbol invalid
        res = body.get("result") or body
        audit = res.get("audit") if isinstance(res, dict) else None
        assert audit in (None, {}, []), f"audit should be null for invalid symbol, got {type(audit).__name__}"


# ---------------------------- Regression endpoints -------------------------

class TestRegressionEndpoints:
    @pytest.mark.parametrize("path", [
        "/api/setups",
        "/api/setups/monitoring",
        "/api/stocks/RELIANCE/audit",
    ])
    def test_endpoints_200(self, auth_client, path):
        r = auth_client.get(f"{BASE_URL}{path}", timeout=60)
        assert r.status_code == 200, f"{path} returned {r.status_code}: {r.text[:300]}"
        _no_valueerror(r.text)
