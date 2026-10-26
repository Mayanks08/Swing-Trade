"""BUY-setup and position alerts (and their push notifications) are raised only from
LIVE-verified data. A SIMULATED/DEMO feed must never put BUY/EXIT alerts in the
Alerts tab while Home says NO TRADES."""

import asyncio
from types import SimpleNamespace

import pytest

import monitoring
import server
from tests.test_alert_dedup import FakeAlerts, _setup


def run(coro):
    return asyncio.run(coro)


# ---------------- server start-up scan ----------------

@pytest.fixture()
def startup_db(monkeypatch):
    db = SimpleNamespace(alerts=FakeAlerts())
    monkeypatch.setattr(server, "db", db)
    monkeypatch.setattr(server, "set_latest", lambda scan: None)

    async def persist(scan):
        return None

    monkeypatch.setattr(server, "persist_latest", persist)
    return db


def _scan(executable_allowed, status):
    return {"created_at": "2026-10-08T06:15:59+00:00", "summary": {}, "top_setups": [_setup("BAJAJ-AUTO")],
            "executable_allowed": executable_allowed, "dashboard": {"status": status}}


def test_initial_scan_on_demo_feed_raises_no_buy_alert(startup_db, monkeypatch):
    monkeypatch.setattr(server.engine, "run_scan", lambda: _scan(False, "RED"))
    run(server._initial_scan())
    assert startup_db.alerts.docs == []


def test_initial_scan_on_live_executable_raises_buy_alert(startup_db, monkeypatch):
    monkeypatch.setattr(server.engine, "run_scan", lambda: _scan(True, "GREEN"))
    run(server._initial_scan())
    assert [d["title"] for d in startup_db.alerts.docs] == ["New BUY setup: BAJAJ-AUTO"]


# ---------------- position monitoring ----------------

class _Cursor:
    def __init__(self, docs):
        self._docs = list(docs)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._docs:
            raise StopAsyncIteration
        return self._docs.pop(0)


class _Holdings:
    def __init__(self):
        self.doc = {"_id": "h1", "symbol": "TCS", "name": "TCS", "sector": "IT", "quantity": 1,
                    "buy_price": 100.0, "stop_loss": 120.0, "target": None, "last_alert_state": None}
        self.updates = []

    def find(self, filt):
        return _Cursor([dict(self.doc)])

    async def update_one(self, filt, upd):
        self.updates.append(upd)


def _monitor(monkeypatch, mode):
    emitted = []
    holdings = _Holdings()
    monkeypatch.setattr(monitoring, "db", SimpleNamespace(holdings=holdings))
    monkeypatch.setattr(monitoring.prov, "status_payload", lambda: {"mode": mode})
    analysis = {"cmp": 110.0, "quote": {"fresh": True, "timestamp": None}, "dma200": None, "uptrend": True,
                "reversal_risk": "LOW", "extension": 1.0, "rsi14": 55, "ema20": 105, "atr14": 2}
    monkeypatch.setattr(monitoring.engine, "analyze_stock", lambda *a, **k: analysis)
    monkeypatch.setattr(monitoring.engine, "catalyst_window", lambda s: {})

    async def emit(*a, **k):
        emitted.append(a)

    async def audit(*a, **k):
        return None

    monkeypatch.setattr(monitoring, "_emit_alert", emit)
    monkeypatch.setattr(monitoring, "_audit", audit)
    out = run(monitoring.refresh_positions("u1", "live", ctx={}))
    return out, emitted, holdings


def test_simulated_feed_never_raises_position_alert(monkeypatch):
    out, emitted, holdings = _monitor(monkeypatch, "SIMULATED")
    assert out[0]["status"] == "STOP / INVALIDATION"  # still shown, but not alerted/pushed
    assert emitted == [] and holdings.updates == []


def test_live_feed_raises_position_alert(monkeypatch):
    out, emitted, holdings = _monitor(monkeypatch, "LIVE")
    assert len(emitted) == 1 and emitted[0][2] == "STOP / INVALIDATION"
    assert holdings.updates == [{"$set": {"last_alert_state": "STOP / INVALIDATION"}}]
