"""End-to-end backend tests for Indian Equity Swing Trading OS."""
import os
import time
import uuid

import pytest
import requests

BASE_URL = os.environ.get("EXPO_PUBLIC_BACKEND_URL", "http://localhost:8001").rstrip("/")


# ---------------- Health / Root ----------------
class TestHealth:
    def test_root(self, api):
        r = api.get(f"{BASE_URL}/api/")
        assert r.status_code == 200
        assert r.json().get("status") == "ok"

    def test_scan_status_public(self, api):
        r = api.get(f"{BASE_URL}/api/scan/status")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] in {"COMPLETE", "PENDING"}
        if body["status"] == "COMPLETE":
            assert "scanned" in body["summary"]


# ---------------- Auth ----------------
class TestAuth:
    def test_login_seeded_user(self, api):
        r = api.post(f"{BASE_URL}/api/auth/login", json={"email": "test@swing.os", "password": "Password123!"})
        assert r.status_code == 200
        d = r.json()
        assert "access_token" in d and "refresh_token" in d
        assert d["user"]["email"] == "test@swing.os"
        assert d["user"].get("role") == "user"

    def test_login_wrong_password(self, api):
        r = api.post(f"{BASE_URL}/api/auth/login", json={"email": "test@swing.os", "password": "wrongpass"})
        assert r.status_code == 401

    def test_signup_short_password_fails(self, api):
        r = api.post(f"{BASE_URL}/api/auth/signup", json={"email": f"x_{uuid.uuid4().hex[:6]}@swing.os", "password": "short"})
        assert r.status_code == 400

    def test_signup_duplicate_email(self, api):
        r = api.post(f"{BASE_URL}/api/auth/signup", json={"email": "test@swing.os", "password": "Password123!"})
        assert r.status_code in (400, 409)

    def test_me_requires_auth(self, api):
        r = api.get(f"{BASE_URL}/api/auth/me")
        assert r.status_code in (401, 403)

    def test_me_with_token(self, api, user_auth):
        r = api.get(f"{BASE_URL}/api/auth/me", headers=user_auth)
        assert r.status_code == 200
        assert r.json()["user"]["email"] == "test@swing.os"

    def test_refresh_rotation_and_old_invalid(self, api):
        pair = api.post(f"{BASE_URL}/api/auth/login", json={"email": "test@swing.os", "password": "Password123!"}).json()
        old_refresh = pair["refresh_token"]
        r1 = api.post(f"{BASE_URL}/api/auth/refresh", json={"refresh_token": old_refresh})
        assert r1.status_code == 200, r1.text
        new_pair = r1.json()
        assert new_pair["access_token"] != pair["access_token"]
        # Old refresh must now be invalid
        r2 = api.post(f"{BASE_URL}/api/auth/refresh", json={"refresh_token": old_refresh})
        assert r2.status_code in (400, 401), f"old refresh must be revoked, got {r2.status_code}"

    def test_logout_revokes_session(self, api):
        pair = api.post(f"{BASE_URL}/api/auth/login", json={"email": "test@swing.os", "password": "Password123!"}).json()
        at = pair["access_token"]
        h = {"Authorization": f"Bearer {at}"}
        # /me works
        assert api.get(f"{BASE_URL}/api/auth/me", headers=h).status_code == 200
        # logout
        r = api.post(f"{BASE_URL}/api/auth/logout", headers=h)
        assert r.status_code == 200
        # subsequent /me should be unauthorized
        r2 = api.get(f"{BASE_URL}/api/auth/me", headers=h)
        assert r2.status_code == 401, f"token should be revoked after logout, got {r2.status_code}"

    def test_admin_login_and_health(self, api, admin_auth):
        r = api.get(f"{BASE_URL}/api/system/health", headers=admin_auth)
        assert r.status_code == 200
        d = r.json()
        assert "components" in d and len(d["components"]) >= 5


# ---------------- Setups / Scan ----------------
class TestSetups:
    def test_setups_top(self, api):
        r = api.get(f"{BASE_URL}/api/setups/top")
        assert r.status_code == 200
        d = r.json()
        assert "top_setups" in d and isinstance(d["top_setups"], list)
        assert len(d["top_setups"]) <= 3
        for s in d["top_setups"]:
            assert s.get("direction", "BUY") == "BUY" or "entry_low" in s
        assert "regime" in d and "summary" in d

    def test_setups_all(self, api):
        r = api.get(f"{BASE_URL}/api/setups")
        assert r.status_code == 200
        d = r.json()
        assert "candidates" in d and "monitoring" in d

    def test_scan_run_requires_auth(self, api):
        r = api.post(f"{BASE_URL}/api/scan/run")
        assert r.status_code in (401, 403)

    def test_scan_run_authed(self, api, user_auth):
        r = api.post(f"{BASE_URL}/api/scan/run?use_ai=false", headers=user_auth, timeout=30)
        assert r.status_code == 200, r.text
        jid = r.json().get("job_id")
        assert jid, "scan/run must return a job_id (async scan)"
        state, j = None, {}
        deadline = time.time() + 240
        while time.time() < deadline:
            j = api.get(f"{BASE_URL}/api/scan/job/{jid}", headers=user_auth, timeout=30).json()
            state = j.get("state")
            if state in ("COMPLETED", "FAILED", "DATA_FRESHNESS_FAILED"):
                break
            time.sleep(1.5)
        assert state in ("COMPLETED", "DATA_FRESHNESS_FAILED"), j
        d = api.get(f"{BASE_URL}/api/setups/top", headers=user_auth, timeout=60).json()
        for k in ("scanned", "rejected", "qualified", "monitoring", "final"):
            assert k in d["summary"]
        assert len(d["top_setups"]) <= 3


class TestStocks:
    def test_stock_detail_valid(self, api):
        r = api.get(f"{BASE_URL}/api/stocks/RELIANCE")
        assert r.status_code == 200, r.text
        d = r.json()
        for k in ("setup", "analysis", "news", "fundamentals", "catalysts"):
            assert k in d

    def test_stock_detail_invalid(self, api):
        r = api.get(f"{BASE_URL}/api/stocks/NOTREAL")
        assert r.status_code == 404

    def test_stock_audit(self, api):
        r = api.get(f"{BASE_URL}/api/stocks/RELIANCE/audit")
        assert r.status_code == 200
        d = r.json()
        # L1-L19
        layers = d.get("layers") or d.get("validation_layers") or d.get("l_layers")
        assert layers is not None, f"audit missing layer list; keys={list(d.keys())}"
        assert len(layers) >= 15
        # 4 univest, qc, decision gate
        assert "univest" in d or "univest_checks" in d
        for k in ("first_pass", "second_pass"):
            assert k in d, f"missing {k} in audit keys={list(d.keys())}"
        assert "contradictions" in d or "contradiction" in d
        assert "reconciliation" in d
        assert "decision_gate" in d


# ---------------- Market ----------------
class TestMarket:
    def test_regime(self, api):
        r = api.get(f"{BASE_URL}/api/market/regime")
        assert r.status_code == 200

    def test_sectors(self, api):
        r = api.get(f"{BASE_URL}/api/market/sectors")
        assert r.status_code == 200
        assert "sectors" in r.json()


# ---------------- Settings / Portfolio ----------------
class TestSettingsAndPortfolio:
    def test_get_settings_default(self, api, user_auth):
        r = api.get(f"{BASE_URL}/api/settings", headers=user_auth)
        assert r.status_code == 200
        d = r.json()
        assert "total_capital" in d

    def test_put_settings(self, api, user_auth):
        payload = {"total_capital": 500000, "max_risk_per_trade_pct": 1.0, "max_capital_per_trade_pct": 15}
        r = api.put(f"{BASE_URL}/api/settings", headers=user_auth, json=payload)
        assert r.status_code == 200
        r2 = api.get(f"{BASE_URL}/api/settings", headers=user_auth).json()
        assert r2["total_capital"] == 500000
        assert r2["max_risk_per_trade_pct"] == 1.0

    def test_holdings_crud_live_and_paper(self, api, user_auth):
        # add paper holding
        payload = {"symbol": "RELIANCE", "quantity": 10, "buy_price": 2500.0, "mode": "paper"}
        r = api.post(f"{BASE_URL}/api/portfolio/holdings", headers=user_auth, json=payload)
        assert r.status_code == 200, r.text
        hid = r.json()["id"]
        # list paper
        lst = api.get(f"{BASE_URL}/api/portfolio/holdings?mode=paper", headers=user_auth).json()
        assert any(h["id"] == hid for h in lst["holdings"])
        # delete (soft)
        d = api.delete(f"{BASE_URL}/api/portfolio/holdings/{hid}", headers=user_auth)
        assert d.status_code == 200
        lst2 = api.get(f"{BASE_URL}/api/portfolio/holdings?mode=paper", headers=user_auth).json()
        assert not any(h["id"] == hid for h in lst2["holdings"])

    def test_portfolio_summary(self, api, user_auth):
        r = api.get(f"{BASE_URL}/api/portfolio/summary?mode=paper", headers=user_auth)
        assert r.status_code == 200
        d = r.json()
        for k in ("invested", "current_value", "unrealized_pnl", "positions"):
            assert k in d

    def test_portfolio_monitor_with_holding(self, api, user_auth):
        # add a holding then monitor
        r = api.post(f"{BASE_URL}/api/portfolio/holdings", headers=user_auth,
                     json={"symbol": "TCS", "quantity": 5, "buy_price": 3500.0, "mode": "paper"})
        assert r.status_code == 200
        hid = r.json()["id"]
        try:
            m = api.get(f"{BASE_URL}/api/portfolio/monitor?mode=paper", headers=user_auth, timeout=60)
            assert m.status_code == 200
            positions = m.json()["positions"]
            valid = {"HOLD", "PROFIT BOOKING WATCH", "CAUTION / REASSESS", "EXIT / SELL",
                     "STOP / INVALIDATION", "TARGET REACHED"}
            for p in positions:
                assert p["status"] in valid, f"unexpected status {p['status']}"
        finally:
            api.delete(f"{BASE_URL}/api/portfolio/holdings/{hid}", headers=user_auth)

    def test_position_size(self, api, user_auth):
        r = api.get(f"{BASE_URL}/api/portfolio/position-size",
                    headers=user_auth, params={"symbol": "RELIANCE", "entry": 2500, "stop": 2400})
        assert r.status_code == 200
        d = r.json()
        assert "quantity" in d and "deploy_value" in d


# ---------------- User isolation ----------------
class TestIsolation:
    def test_two_users_isolation(self, api, user_auth, fresh_user):
        other_auth = {"Authorization": f"Bearer {fresh_user['access_token']}"}
        # add holding as fresh user
        r = api.post(f"{BASE_URL}/api/portfolio/holdings", headers=other_auth,
                     json={"symbol": "INFY", "quantity": 7, "buy_price": 1500.0, "mode": "paper"})
        assert r.status_code == 200
        hid = r.json()["id"]
        try:
            # existing seeded user must not see it
            lst = api.get(f"{BASE_URL}/api/portfolio/holdings?mode=paper", headers=user_auth).json()
            assert not any(h["id"] == hid for h in lst["holdings"])
            # fresh user sees it
            lst2 = api.get(f"{BASE_URL}/api/portfolio/holdings?mode=paper", headers=other_auth).json()
            assert any(h["id"] == hid for h in lst2["holdings"])
        finally:
            api.delete(f"{BASE_URL}/api/portfolio/holdings/{hid}", headers=other_auth)


# ---------------- Alerts ----------------
class TestAlerts:
    def test_alerts_requires_auth(self, api):
        r = api.get(f"{BASE_URL}/api/alerts")
        assert r.status_code in (401, 403)

    def test_alerts_list_and_read_flow(self, api, user_auth):
        r = api.get(f"{BASE_URL}/api/alerts", headers=user_auth)
        assert r.status_code == 200
        d = r.json()
        assert "alerts" in d and "unread" in d
        if d["alerts"]:
            aid = d["alerts"][0]["id"]
            r2 = api.put(f"{BASE_URL}/api/alerts/{aid}/read", headers=user_auth)
            assert r2.status_code == 200
            # verify read flag
            d2 = api.get(f"{BASE_URL}/api/alerts", headers=user_auth).json()
            matched = [a for a in d2["alerts"] if a["id"] == aid]
            assert matched and matched[0]["read"] is True
        # read all
        r3 = api.post(f"{BASE_URL}/api/alerts/read-all", headers=user_auth)
        assert r3.status_code == 200
        d3 = api.get(f"{BASE_URL}/api/alerts", headers=user_auth).json()
        assert d3["unread"] == 0


# ---------------- System health auth ----------------
class TestSystemHealth:
    def test_system_health_requires_auth(self, api):
        r = api.get(f"{BASE_URL}/api/system/health")
        assert r.status_code in (401, 403)
