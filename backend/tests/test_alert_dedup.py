"""Alert de-duplication — same unchanged setup across repeated scans must
produce exactly ONE alert; a material change (entry/SL/T1/T2) makes a new one.
"""

import asyncio
from types import SimpleNamespace

import pytest

import routes_setups as rs


class FakeAlerts:
    def __init__(self):
        self.docs: list[dict] = []

    async def update_one(self, filt, update, upsert=False):
        match = next((d for d in self.docs if all(d.get(k) == v for k, v in filt.items())), None)
        if match is None and upsert:
            self.docs.append(dict(update.get("$setOnInsert", {})))

    async def insert_one(self, doc):
        self.docs.append(dict(doc))

    async def find_one(self, filt):
        def ok(d):
            for k, v in filt.items():
                if isinstance(v, dict) and "$gte" in v:
                    if not (d.get(k, "") >= v["$gte"]):
                        return False
                elif d.get(k) != v:
                    return False
            return True
        return next((d for d in self.docs if ok(d)), None)


class FakeScans:
    async def insert_one(self, doc):
        return None


@pytest.fixture()
def fakedb(monkeypatch):
    db = SimpleNamespace(alerts=FakeAlerts(), scans=FakeScans())
    monkeypatch.setattr(rs, "db", db)
    return db


def _setup(symbol="RELIANCE", entry=(100, 102), sl=95, t1=110, t2=120, rr=2.0):
    return {"symbol": symbol, "name": symbol, "entry_low": entry[0], "entry_high": entry[1],
            "stop_loss": sl, "t1": t1, "t2": t2, "rr": rr}


def _scan(setups):
    return {"created_at": "2026-06-05T10:00:00+00:00", "regime": {}, "summary": {}, "top_setups": setups,
            "executable_allowed": True, "no_setup_reason": None,
            "dashboard": {"status": "GREEN" if setups else "RED"}}


def run(coro):
    return asyncio.run(coro)


def test_same_setup_20_scans_one_alert(fakedb):
    s = _setup()
    for _ in range(20):
        run(rs._persist_scan(_scan([s])))
    new_setup_alerts = [d for d in fakedb.alerts.docs if d.get("type") == "new_setup"]
    assert len(new_setup_alerts) == 1  # exactly one, regardless of scan frequency


def test_material_change_creates_new_alert(fakedb):
    run(rs._persist_scan(_scan([_setup(sl=95)])))
    run(rs._persist_scan(_scan([_setup(sl=97)])))  # SL changed -> material
    alerts = [d for d in fakedb.alerts.docs if d.get("type") == "new_setup"]
    assert len(alerts) == 2


def test_no_setup_deduped_within_window(fakedb):
    for _ in range(5):
        run(rs._persist_scan(_scan([])))
    no_setups = [d for d in fakedb.alerts.docs if d.get("type") == "no_setup"]
    assert len(no_setups) == 1


def test_demo_scan_emits_no_buy_alerts(fakedb):
    """Simulated/DEMO (not executable) must NEVER create real BUY alerts."""
    demo = {"created_at": "2026-06-05T10:00:00+00:00", "regime": {}, "summary": {}, "top_setups": [_setup()],
            "executable_allowed": False, "no_setup_reason": "Live market data verification incomplete.",
            "dashboard": {"status": "RED"}}
    run(rs._persist_scan(demo))
    assert not [d for d in fakedb.alerts.docs if d.get("type") == "new_setup"]
    assert [d for d in fakedb.alerts.docs if d.get("type") == "no_setup"]
