"""Part 2 API-level regression tests (iteration 5) — external preview URL.

Covers:
- Backtest Lab endpoint shape + determinism + disclaimer
- Execution firewall revalidate endpoint (SIMULATED must block, invalid 404)
- Catalyst window + patterns + candles on /api/stocks/{sym}
- Server-side monitoring lifecycle + alert dedup (last_alert_state)
- Audit trail preserved (candidate_quality, 19 layers, univest, firewall)
- Strict safe mode (/api/provider/status + /api/setups/top)
- Existing endpoints unbroken
"""
import os
import time
import pytest
import requests

BASE_URL = os.environ.get("EXPO_PUBLIC_BACKEND_URL", "http://localhost:8001").rstrip("/")
EMAIL = "test@swing.os"
PASSWORD = "Password123!"


@pytest.fixture(scope="module")
def token():
    r = requests.post(f"{BASE_URL}/api/auth/login", json={"email": EMAIL, "password": PASSWORD}, timeout=30)
    assert r.status_code == 200, r.text
    body = r.json()
    return body.get("access_token") or body.get("token")


@pytest.fixture
def auth(token):
    return {"Authorization": f"Bearer {token}"}


# -------- Backtest Lab --------
class TestBacktestLab:
    def test_backtest_shape_and_disclaimer(self, auth):
        r = requests.post(f"{BASE_URL}/api/backtest/run", json={"hold_max": 15}, headers=auth, timeout=60)
        assert r.status_code == 200, r.text
        b = r.json()
        for k in ("trades", "wins", "losses", "win_rate", "avg_win_pct", "avg_loss_pct",
                  "expectancy_pct", "profit_factor", "max_drawdown_pct", "trade_log", "disclaimer"):
            assert k in b, f"missing {k}: {list(b.keys())}"
        assert isinstance(b["trade_log"], list)
        for t in b["trade_log"]:
            assert t["reason"] in ("stop", "target", "time")
            assert 0 <= t["held"] <= 15

    def test_backtest_deterministic(self, auth):
        r1 = requests.post(f"{BASE_URL}/api/backtest/run", json={"hold_max": 15}, headers=auth, timeout=60).json()
        r2 = requests.post(f"{BASE_URL}/api/backtest/run", json={"hold_max": 15}, headers=auth, timeout=60).json()
        # Deterministic key metrics
        assert r1["trades"] == r2["trades"]
        assert r1["win_rate"] == r2["win_rate"]
        assert r1["expectancy_pct"] == r2["expectancy_pct"]
        assert r1["max_drawdown_pct"] == r2["max_drawdown_pct"]


# -------- Execution firewall revalidate --------
class TestRevalidate:
    def test_simulated_blocks_execution(self, auth):
        r = requests.post(f"{BASE_URL}/api/execution/RELIANCE/revalidate", headers=auth, timeout=30)
        assert r.status_code == 200, r.text
        v = r.json()
        assert v["verdict"] == "LIVE DATA REQUIRED"
        assert v["executable_allowed"] is False
        assert isinstance(v.get("blocking_reasons", []), list) and len(v["blocking_reasons"]) >= 1
        # Must never imply an order was placed
        note = (v.get("note") or "").lower()
        assert "no order" in note or "not placed" in note or "never" in note or "read-only" in note or "no buy" in note, note

    def test_invalid_symbol_404(self, auth):
        r = requests.post(f"{BASE_URL}/api/execution/ZZZZZZ/revalidate", headers=auth, timeout=30)
        assert r.status_code == 404, r.text


# -------- Catalyst + candles + patterns --------
class TestStockDetail:
    def test_candles_patterns_catalyst(self, auth):
        r = requests.get(f"{BASE_URL}/api/stocks/TCS", headers=auth, timeout=30)
        assert r.status_code == 200, r.text
        s = r.json()
        a = s.get("analysis") or s
        assert "candles" in a and isinstance(a["candles"], list) and len(a["candles"]) >= 50
        c0 = a["candles"][0]
        for k in ("date", "open", "high", "low", "close", "volume"):
            assert k in c0
        assert isinstance(a.get("patterns"), list)
        cat = a.get("catalysts") or s.get("catalysts")
        assert cat is not None
        assert cat["window"] == "next 3-15 trading sessions"
        assert cat["status"] in ("CLEAR", "BLOCKING", "UNKNOWN")
        for e in cat.get("events", []):
            assert "source" in e and "classification" in e and "in_sessions" in e and "material_negative" in e


# -------- Monitoring + lifecycle alerts + dedup --------
class TestMonitoringAndAlerts:
    @pytest.fixture(autouse=True)
    def _holding(self, auth):
        # cleanup first
        resp = requests.get(f"{BASE_URL}/api/portfolio/holdings", headers=auth, timeout=30).json()
        existing = resp.get("holdings", resp) if isinstance(resp, dict) else resp
        for h in existing:
            if h.get("symbol") == "TCS" and h.get("mode") == "live":
                requests.delete(f"{BASE_URL}/api/portfolio/holdings/{h['id']}", headers=auth, timeout=15)
        r = requests.post(f"{BASE_URL}/api/portfolio/holdings",
                          json={"symbol": "TCS", "quantity": 10, "buy_price": 3500,
                                "mode": "live", "stop_loss": 3300, "target": 3900},
                          headers=auth, timeout=30)
        assert r.status_code in (200, 201), r.text
        self.hid = r.json().get("id")
        yield
        if self.hid:
            requests.delete(f"{BASE_URL}/api/portfolio/holdings/{self.hid}", headers=auth, timeout=15)

    def test_monitor_lifecycle_and_dedup(self, auth):
        valid = {"HOLD", "PROFIT BOOKING", "PROFIT PROTECTION", "CAUTION / REASSESS",
                 "EXIT / SELL", "STOP / INVALIDATION", "TARGET REACHED",
                 "DATA STALE", "DATA UNAVAILABLE"}
        r1 = requests.get(f"{BASE_URL}/api/portfolio/monitor", headers=auth, timeout=60)
        assert r1.status_code == 200, r1.text
        body = r1.json()
        positions = body.get("positions") if isinstance(body, dict) else body
        assert positions, body
        tcs = next((p for p in positions if p.get("symbol") == "TCS"), None)
        assert tcs, positions
        assert tcs.get("status") in valid or tcs.get("lifecycle") in valid, tcs
        assert "data_status" in tcs
        assert "reason" in tcs

        # alerts count before second monitor call
        a1 = requests.get(f"{BASE_URL}/api/alerts", headers=auth, timeout=30).json()
        alerts1 = a1 if isinstance(a1, list) else a1.get("alerts", [])
        n1 = sum(1 for x in alerts1 if "TCS" in str(x))

        # second call should not duplicate on unchanged state
        r2 = requests.get(f"{BASE_URL}/api/portfolio/monitor", headers=auth, timeout=60)
        assert r2.status_code == 200
        a2 = requests.get(f"{BASE_URL}/api/alerts", headers=auth, timeout=30).json()
        alerts2 = a2 if isinstance(a2, list) else a2.get("alerts", [])
        n2 = sum(1 for x in alerts2 if "TCS" in str(x))
        # Allow equal (dedup) — must not create another identical lifecycle alert
        assert n2 <= n1, f"dedup failed: n1={n1} n2={n2}"


# -------- Audit preserved + strict safe mode --------
class TestAuditAndSafeMode:
    def test_audit_preserved(self, auth):
        r = requests.get(f"{BASE_URL}/api/stocks/TCS/audit", headers=auth, timeout=30)
        assert r.status_code == 200, r.text
        a = r.json()
        for k in ("candidate_quality", "layers", "univest", "first_pass", "second_pass",
                  "contradictions", "reconciliation", "decision_gate"):
            assert k in a, f"missing {k}"
        assert len(a["layers"]) == 19
        setups = a.get("setups") or []
        for s in setups:
            assert s.get("executable") is False

    def test_provider_simulated(self):
        r = requests.get(f"{BASE_URL}/api/provider/status", timeout=15)
        assert r.status_code == 200
        p = r.json()
        assert p["mode"] == "SIMULATED"
        assert p["executable_allowed"] is False

    def test_setups_strict(self, auth):
        r = requests.get(f"{BASE_URL}/api/setups/top", headers=auth, timeout=60)
        assert r.status_code == 200
        s = r.json()
        assert s["data_feed"]["mode"] == "SIMULATED"
        assert s["summary"]["final"] == 0
        for t in s.get("top_setups", []):
            assert t.get("executable") is False


# -------- Existing endpoints unbroken --------
class TestExisting:
    def test_core_endpoints(self, auth):
        for path in ("/api/portfolio/holdings", "/api/portfolio/summary",
                     "/api/settings", "/api/alerts",
                     "/api/market/regime", "/api/market/sectors",
                     "/api/system/health"):
            r = requests.get(f"{BASE_URL}{path}", headers=auth, timeout=30)
            assert r.status_code == 200, f"{path} -> {r.status_code}"

    def test_alerts_read_all(self, auth):
        r = requests.post(f"{BASE_URL}/api/alerts/read-all", headers=auth, timeout=15)
        assert r.status_code in (200, 204)

    def test_scan(self, auth):
        r = requests.post(f"{BASE_URL}/api/scan/run", headers=auth, timeout=30)
        assert r.status_code == 200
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
