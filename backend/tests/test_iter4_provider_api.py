"""Iteration-4 API regression: Upstox V3 provider abstraction + STRICT safe mode.

Invariants in SIMULATED mode (no UPSTOX_ACCESS_TOKEN configured):
- /api/provider/status => provider=mock-sim-v1, kind=SIMULATED, executable_allowed=false,
  label 'SIMULATED / DEMO', note mentions LIVE DATA REQUIRED
- /api/scan/run + /api/setups/top => data_feed.mode=SIMULATED, executable_allowed=false,
  summary.final=0, no_setup_reason mentions LIVE DATA REQUIRED, every top_setup.executable=false
- /api/stocks/{sym} quote carries freshness metadata
- /api/stocks/{sym}/audit still exposes 19 layers / 4 univest / quality pre-filter /
  first+second pass / contradictions / reconciliation / decision_gate; setups now carry 'executable'
"""
import os
import time

import pytest
import requests

BASE_URL = (os.environ.get("EXPO_PUBLIC_BACKEND_URL") or "").rstrip("/")
pytestmark = pytest.mark.skipif(not BASE_URL, reason="EXPO_PUBLIC_BACKEND_URL not set")

EMAIL = "test@swing.os"
PASSWORD = "Password123!"


@pytest.fixture(scope="module")
def token():
    r = requests.post(f"{BASE_URL}/api/auth/login",
                      json={"email": EMAIL, "password": PASSWORD}, timeout=30)
    assert r.status_code == 200, r.text
    return r.json()["access_token"]


@pytest.fixture(scope="module")
def auth(token):
    return {"Authorization": f"Bearer {token}"}


class TestProviderStatus:
    def test_provider_status_simulated(self):
        r = requests.get(f"{BASE_URL}/api/provider/status", timeout=30)
        assert r.status_code == 200, r.text
        p = r.json()
        # Provider is groww-v1 when creds exist (safe-mode fallback keeps it
        # SIMULATED while the live feed is blocked), else mock-sim-v1.
        assert p["provider"] in ("mock-sim-v1", "groww-v1")
        assert p["kind"] == "SIMULATED"
        assert p["mode"] == "SIMULATED"
        assert p["label"] == "SIMULATED / DEMO"
        assert p["verified"] is False
        assert p["executable_allowed"] is False
        assert p["simulated"] is True
        assert "LIVE DATA REQUIRED" in (p.get("note") or "")


class TestStrictSafeMode:
    @pytest.fixture(scope="class")
    def scan(self, auth):
        r = requests.post(f"{BASE_URL}/api/scan/run", headers=auth, timeout=30)
        assert r.status_code == 200, r.text
        jid = r.json().get("job_id")
        assert jid, "scan/run must return a job_id (async scan)"
        state, j = None, {}
        deadline = time.time() + 240
        while time.time() < deadline:
            j = requests.get(f"{BASE_URL}/api/scan/job/{jid}", headers=auth, timeout=30).json()
            state = j.get("state")
            if state in ("COMPLETED", "FAILED", "DATA_FRESHNESS_FAILED"):
                break
            time.sleep(1.5)
        assert state in ("COMPLETED", "DATA_FRESHNESS_FAILED"), j
        top = requests.get(f"{BASE_URL}/api/setups/top", headers=auth, timeout=60)
        assert top.status_code == 200
        return top.json()

    def test_scan_simulated_blocks_execution(self, scan):
        df = scan["data_feed"]
        assert df["mode"] == "SIMULATED"
        assert df["executable_allowed"] is False
        assert scan["summary"]["final"] == 0
        assert "LIVE DATA REQUIRED" in (scan.get("no_setup_reason") or "")

    def test_every_top_setup_non_executable(self, scan):
        assert isinstance(scan["top_setups"], list)
        for s in scan["top_setups"]:
            assert s.get("executable") is False, f"setup must be non-executable: {s.get('symbol')}"

    def test_setups_top_endpoint_matches(self, auth):
        r = requests.get(f"{BASE_URL}/api/setups/top", headers=auth, timeout=60)
        assert r.status_code == 200, r.text
        p = r.json()
        df = p["data_feed"]
        assert df["mode"] == "SIMULATED"
        assert df["executable_allowed"] is False
        assert "LIVE DATA REQUIRED" in (p.get("no_setup_reason") or "")
        for s in p.get("top_setups", []):
            assert s.get("executable") is False


class TestFreshnessMetadata:
    def test_quote_has_freshness_fields(self, auth):
        r = requests.get(f"{BASE_URL}/api/stocks/RELIANCE", headers=auth, timeout=60)
        assert r.status_code == 200, r.text
        q = r.json()["analysis"]["quote"]
        for key in ("source", "provider_timestamp", "received_at",
                    "age_seconds", "session", "quality", "fresh", "simulated"):
            assert key in q, f"missing freshness field: {key}"
        assert q["source"] == "mock-sim-v1"
        assert q["simulated"] is True
        assert isinstance(q["age_seconds"], int)


class TestAuditPreserved:
    @pytest.fixture(scope="class")
    def audit(self, auth):
        r = requests.get(f"{BASE_URL}/api/stocks/RELIANCE/audit", headers=auth, timeout=120)
        assert r.status_code == 200, r.text
        return r.json()

    def test_structure_preserved(self, audit):
        for key in ("layers", "univest", "candidate_quality", "first_pass",
                    "second_pass", "contradictions", "reconciliation", "decision_gate"):
            assert key in audit, f"missing audit field: {key}"
        assert len(audit["layers"]) == 19
        assert len(audit["univest"]) == 4

    def test_setups_carry_executable_flag(self, audit):
        setup = audit.get("setup")
        if setup:
            assert "executable" in setup, "setup must carry 'executable' flag"
            assert setup["executable"] is False  # SIMULATED => never executable

    def test_unknown_never_passes(self, auth):
        # TCS has L9 UNKNOWN (fundamental), TECHM has L17 UNKNOWN per iter-2 contract
        for sym in ("TCS", "TECHM"):
            r = requests.get(f"{BASE_URL}/api/stocks/{sym}/audit", headers=auth, timeout=120)
            assert r.status_code == 200, r.text
            a = r.json()
            setup = a.get("setup") or {}
            assert setup.get("final_status") != "BUY", \
                f"{sym} must not be BUY (UNKNOWN firewall)"
            assert a.get("execution_firewall", {}).get("status") == "HOLD"


class TestSystemHealth:
    def test_health_components(self, auth):
        r = requests.get(f"{BASE_URL}/api/system/health", headers=auth, timeout=60)
        assert r.status_code == 200, r.text
        h = r.json()
        assert "components" in h
        names = [c.get("name") for c in h["components"]]
        assert any("Candidate Quality" in n for n in names if n)
        assert "data_feed" in h
        assert h.get("universe", 0) > 0


class TestExistingEndpoints:
    def test_auth_me(self, auth):
        r = requests.get(f"{BASE_URL}/api/auth/me", headers=auth, timeout=30)
        assert r.status_code == 200
        body = r.json()
        user = body.get("user") or body
        assert user.get("email") == EMAIL

    def test_market_regime(self, auth):
        r = requests.get(f"{BASE_URL}/api/market/regime", headers=auth, timeout=30)
        assert r.status_code == 200

    def test_market_sectors(self, auth):
        r = requests.get(f"{BASE_URL}/api/market/sectors", headers=auth, timeout=30)
        assert r.status_code == 200

    def test_portfolio_summary(self, auth):
        r = requests.get(f"{BASE_URL}/api/portfolio/summary", headers=auth, timeout=30)
        assert r.status_code == 200

    def test_portfolio_monitor(self, auth):
        r = requests.get(f"{BASE_URL}/api/portfolio/monitor", headers=auth, timeout=30)
        assert r.status_code == 200

    def test_settings_roundtrip(self, auth):
        r = requests.get(f"{BASE_URL}/api/settings", headers=auth, timeout=30)
        assert r.status_code == 200
        body = r.json()
        r2 = requests.put(f"{BASE_URL}/api/settings", headers=auth, json=body, timeout=30)
        assert r2.status_code == 200

    def test_alerts_list_and_read_all(self, auth):
        r = requests.get(f"{BASE_URL}/api/alerts", headers=auth, timeout=30)
        assert r.status_code == 200
        r2 = requests.post(f"{BASE_URL}/api/alerts/read-all", headers=auth, timeout=30)
        assert r2.status_code in (200, 204)

    def test_portfolio_holding_crud(self, auth):
        payload = {"symbol": "RELIANCE", "quantity": 1, "buy_price": 2500,
                   "stop_loss": 2400, "target": 2700, "mode": "paper"}
        c = requests.post(f"{BASE_URL}/api/portfolio/holdings", headers=auth,
                          json=payload, timeout=30)
        assert c.status_code in (200, 201), c.text
        body = c.json()
        hid = body.get("id") or body.get("_id") or body.get("holding_id")
        if hid:
            d = requests.delete(f"{BASE_URL}/api/portfolio/holdings/{hid}",
                                headers=auth, timeout=30)
            assert d.status_code in (200, 204)
