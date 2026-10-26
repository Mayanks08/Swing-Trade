"""Iteration 3 API regression: FRESH SCAN + candidate-quality pre-filter + data_feed.

Covers:
- POST /api/scan/run: new summary keys (universe/scanned/quality_filtered/validated/
  rejected/qualified/monitoring/final), data_feed{provider,simulated,status,
  fresh_count,total,timestamp,note}, no_setup_reason semantics, scan freshness.
- GET /api/setups/top and /api/setups: expose data_feed, no_setup_reason, filtered[].
- Pre-filter: filtered[] contains FAIL / UNKNOWN quality_status entries; audits
  of those symbols reflect candidate_quality + decision_gate step correctly.
- Every BUY has quality_status PASS and zero UNKNOWN L1-L19 layers.
- /api/system/health includes universe/quality_filtered/validated/data_feed.
"""

import os
import time
from datetime import datetime

import pytest
import requests

BASE_URL = (os.environ.get("EXPO_PUBLIC_BACKEND_URL", "").rstrip("/")
            or os.environ.get("EXPO_BACKEND_URL", "").rstrip("/"))
if not BASE_URL:
    raise RuntimeError("EXPO_PUBLIC_BACKEND_URL not set")

USER = {"email": "test@swing.os", "password": "Password123!"}

PREFILTER_GATE_STEP = "Candidate quality (liquidity + fundamental + data) passed"
DATA_FW_GATE_STEP = "Data-quality firewall (not stale/contradictory/missing)"


# ---- fixtures ----
@pytest.fixture(scope="module")
def client():
    s = requests.Session()
    s.headers.update({"Content-Type": "application/json"})
    r = s.post(f"{BASE_URL}/api/auth/login", json=USER, timeout=30)
    assert r.status_code == 200, f"login failed: {r.status_code} {r.text}"
    token = r.json().get("access_token") or r.json().get("token")
    assert token, "no token in login response"
    s.headers["Authorization"] = f"Bearer {token}"
    return s


def _run_scan_sync(client, timeout_s=240):
    """Drive the async Fresh Scan job to a terminal state and return the
    published fresh result (from /api/setups/top). /api/scan/run is now
    asynchronous: it returns a job_id immediately and the full scan runs in
    the background so the gateway never times out."""
    r = client.post(f"{BASE_URL}/api/scan/run", timeout=30)
    assert r.status_code == 200, f"scan/run -> {r.status_code} {r.text[:200]}"
    job = r.json()
    jid = job.get("job_id")
    assert jid, f"no job_id in scan/run response: {job}"
    state = job.get("state")
    j = job
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        jr = client.get(f"{BASE_URL}/api/scan/job/{jid}", timeout=30)
        assert jr.status_code == 200, f"scan/job -> {jr.status_code}"
        j = jr.json()
        state = j.get("state")
        if state in ("COMPLETED", "FAILED", "DATA_FRESHNESS_FAILED"):
            break
        time.sleep(1.5)
    assert state in ("COMPLETED", "DATA_FRESHNESS_FAILED"), f"scan job did not finish: {j}"
    return client.get(f"{BASE_URL}/api/setups/top", timeout=60).json()


@pytest.fixture(scope="module")
def scan_payload(client):
    return _run_scan_sync(client)


def _audit(client, symbol):
    r = client.get(f"{BASE_URL}/api/stocks/{symbol}/audit", timeout=120)
    assert r.status_code == 200
    return r.json()


def _gate(audit):
    return {g["step"]: g["status"] for g in audit["decision_gate"]}


# ---- /api/scan/run shape ----
class TestScanRunShape:
    def test_summary_has_all_new_keys(self, scan_payload):
        s = scan_payload["summary"]
        for key in ("universe", "scanned", "quality_filtered", "validated",
                    "rejected", "qualified", "monitoring", "final"):
            assert key in s, f"missing summary key: {key}"
            assert isinstance(s[key], int)
        assert s["universe"] > 0
        assert s["scanned"] == s["universe"]  # genuine full-universe scan

    def test_data_feed_shape_simulated(self, scan_payload):
        df = scan_payload["data_feed"]
        assert df is not None
        # With Groww creds configured, provider name is groww-v1 but the
        # safe-mode fallback keeps kind/mode SIMULATED (blocked live feed).
        assert df["provider"] in ("mock-sim-v1", "groww-v1")
        assert df["simulated"] is True
        assert df["status"] in ("OK", "STALE", "DEGRADED", "UNAVAILABLE", "SIMULATED")
        assert isinstance(df["fresh_count"], int)
        assert isinstance(df["total"], int)
        assert df["fresh_count"] <= df["total"]
        # timestamp parses
        datetime.fromisoformat(df["timestamp"].replace("Z", "+00:00"))
        assert "note" in df and df["note"]

    def test_no_setup_reason_semantics(self, scan_payload):
        # Iteration-4: in SIMULATED mode no_setup_reason MUST always mention
        # 'LIVE DATA REQUIRED' regardless of whether demo setups are present
        # (demo cards are non-executable).
        reason = scan_payload.get("no_setup_reason")
        df = scan_payload["data_feed"]
        if df.get("mode") == "SIMULATED" or df.get("simulated") is True:
            assert isinstance(reason, str) and "LIVE DATA REQUIRED" in reason, \
                f"SIMULATED mode must surface LIVE DATA REQUIRED reason, got: {reason}"
        elif scan_payload["top_setups"]:
            assert reason is None, f"reason should be null when setups exist: {reason}"
        else:
            assert isinstance(reason, str) and reason.strip(), \
                "no_setup_reason must be non-empty string when no setups"


class TestScanFreshness:
    """Two sequential scans must advance the timestamp (genuine fresh scan)."""

    def test_timestamp_advances(self, client):
        a = _run_scan_sync(client)
        time.sleep(1.1)
        b = _run_scan_sync(client)
        ts_a = a["data_feed"]["timestamp"]
        ts_b = b["data_feed"]["timestamp"]
        assert ts_b != ts_a, "data_feed.timestamp did not advance between scans"
        assert b["created_at"] != a["created_at"]


# ---- /api/setups/top & /api/setups exposure ----
class TestSetupsExposure:
    def test_top_exposes_data_feed_and_reason(self, client, scan_payload):
        r = client.get(f"{BASE_URL}/api/setups/top", timeout=60)
        assert r.status_code == 200
        d = r.json()
        assert "data_feed" in d and d["data_feed"]["simulated"] is True
        assert "no_setup_reason" in d
        assert "top_setups" in d

    def test_setups_exposes_filtered_and_reason(self, client, scan_payload):
        r = client.get(f"{BASE_URL}/api/setups", timeout=60)
        assert r.status_code == 200
        d = r.json()
        assert "filtered" in d and isinstance(d["filtered"], list)
        assert "no_setup_reason" in d
        # If prefilter did any work, filtered has entries
        s = scan_payload["summary"]
        excluded = s["universe"] - s["quality_filtered"]
        if excluded > 0:
            assert len(d["filtered"]) > 0, \
                "filtered[] empty but prefilter excluded symbols"


# ---- Pre-filter correctness ----
class TestPreFilter:
    def test_filtered_entries_have_quality_status_and_reasons(self, client):
        d = client.get(f"{BASE_URL}/api/setups", timeout=60).json()
        for item in d["filtered"]:
            assert "symbol" in item
            assert item.get("quality_status") in ("FAIL", "UNKNOWN"), \
                f"filtered entry has unexpected status: {item.get('quality_status')}"
            # reasons must be present + non-empty
            reasons = item.get("reasons") or item.get("reason")
            assert reasons, f"filtered entry {item['symbol']} missing reasons"

    def test_fail_filtered_symbol_audit_consistency(self, client):
        d = client.get(f"{BASE_URL}/api/setups", timeout=60).json()
        fails = [x for x in d["filtered"] if x.get("quality_status") == "FAIL"]
        if not fails:
            pytest.skip("no FAIL-filtered symbols this scan")
        sym = fails[0]["symbol"]
        a = _audit(client, sym)
        assert a["candidate_quality"]["status"] == "FAIL"
        g = _gate(a)
        assert g.get(PREFILTER_GATE_STEP) == "FAIL"
        assert a["execution_firewall"]["status"] != "PASS"
        assert a["setup"]["final_status"] != "BUY"

    def test_unknown_filtered_symbol_audit_consistency(self, client):
        d = client.get(f"{BASE_URL}/api/setups", timeout=60).json()
        unks = [x for x in d["filtered"] if x.get("quality_status") == "UNKNOWN"]
        if not unks:
            pytest.skip("no UNKNOWN-filtered symbols this scan")
        sym = unks[0]["symbol"]
        a = _audit(client, sym)
        assert a["candidate_quality"]["status"] == "UNKNOWN"
        assert a["setup"]["final_status"] != "BUY"


# ---- BUY invariants ----
class TestBuyInvariants:
    def test_every_buy_has_quality_pass_and_no_unknowns(self, client, scan_payload):
        buys = [s for s in scan_payload["top_setups"] if s.get("final_status") == "BUY"]
        if not buys:
            pytest.skip("no BUY setups in this scan")
        for s in buys:
            assert s.get("quality_status") == "PASS", \
                f"BUY {s['symbol']} has quality_status={s.get('quality_status')}"
            a = _audit(client, s["symbol"])
            unknowns = [l["id"] for l in a["layers"] if l["status"] == "UNKNOWN"]
            assert not unknowns, \
                f"BUY {s['symbol']} has UNKNOWN layers: {unknowns}"
            assert a["candidate_quality"]["status"] == "PASS"
            g = _gate(a)
            assert g.get(PREFILTER_GATE_STEP) == "PASS"
            assert g.get(DATA_FW_GATE_STEP) == "PASS"


# ---- /api/system/health ----
class TestSystemHealth:
    def test_health_includes_new_fields(self, client):
        r = client.get(f"{BASE_URL}/api/system/health", timeout=60)
        assert r.status_code == 200, r.text
        d = r.json()
        # the new counts must appear somewhere in the payload
        text = str(d)
        for key in ("universe", "quality_filtered", "validated", "data_feed"):
            assert key in text, f"system/health missing '{key}'"

    def test_health_has_candidate_quality_component(self, client):
        d = client.get(f"{BASE_URL}/api/system/health", timeout=60).json()
        txt = str(d).lower()
        assert "candidate quality" in txt or "candidate_quality" in txt, \
            "system/health missing 'Candidate Quality' component"
