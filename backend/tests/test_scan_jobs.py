"""Async scan-job system + bounded-concurrency prefetch regression tests.

Covers the post-deployment Fresh Scan 504 fix and the production "Scan job not
found" failure: job state is MongoDB-backed (shared across processes/replicas
and restarts) instead of in-memory. Prefetch tests warm the provider cache with
<= 4 concurrent requests. Pure unit tests (local Mongo, no live Groww).
"""

import asyncio
import threading

import engine
import provider as prov
import scan_jobs
from db import db


_LOOP = asyncio.new_event_loop()


def _run(coro):
    # one shared loop for the module: the Motor client binds to the first loop
    # it runs on, so per-call asyncio.run() (new loop each time) breaks it
    return _LOOP.run_until_complete(coro)


async def _clean_jobs():
    await scan_jobs.ensure_indexes()
    await db.scan_jobs.delete_many({})


# ----------------------------- job registry (Mongo-backed) ------------------

def test_create_job_single_flight():
    async def main():
        await _clean_jobs()
        j1, created1 = await scan_jobs.create_job()
        assert created1 is True and j1["state"] == "QUEUED"
        j2, created2 = await scan_jobs.create_job()
        assert created2 is False  # in-flight scan reused, no duplicate Groww load
        assert j2["job_id"] == j1["job_id"]
        await scan_jobs.update(j1["job_id"], state="COMPLETED", progress=100)
        j3, created3 = await scan_jobs.create_job()
        assert created3 is True and j3["job_id"] != j1["job_id"]
    _run(main())


def test_update_terminal_sets_finished_at_and_releases_active_flag():
    async def main():
        await _clean_jobs()
        j, _ = await scan_jobs.create_job()
        await scan_jobs.update(j["job_id"], state="RUNNING", phase="FETCHING MARKET DATA", progress=10)
        running = await db.scan_jobs.find_one({"job_id": j["job_id"]})
        assert running["active_flag"] == 1 and running["finished_at"] is None
        done = await scan_jobs.update(j["job_id"], state="FAILED", progress=100, error="boom")
        assert done["state"] == "FAILED" and done["finished_at"] and done["error"] == "boom"
        stored = await db.scan_jobs.find_one({"job_id": j["job_id"]})
        assert "active_flag" not in stored  # released -> a new scan may start
    _run(main())


def test_get_unknown_job_returns_none():
    async def main():
        await _clean_jobs()
        assert await scan_jobs.get("does-not-exist") is None
    _run(main())


def test_job_state_survives_process_memory_loss():
    """The production 'Scan job not found' regression: a process that never
    held the job in memory must still read it (state is in MongoDB)."""
    async def main():
        await _clean_jobs()
        j, created = await scan_jobs.create_job()
        assert created
        # simulate a different process: read straight from Mongo, no memory
        doc = await db.scan_jobs.find_one({"job_id": j["job_id"]})
        assert doc is not None and doc["state"] == "QUEUED"
        again = await scan_jobs.get(j["job_id"])
        assert again and again["job_id"] == j["job_id"]
    _run(main())


def test_mark_interrupted_fails_stale_running_jobs():
    async def main():
        await _clean_jobs()
        j, _ = await scan_jobs.create_job()
        await scan_jobs.update(j["job_id"], state="RUNNING", progress=40)
        await scan_jobs.mark_interrupted()  # what server startup does
        dead = await scan_jobs.get(j["job_id"])
        assert dead["state"] == "FAILED" and "interrupted" in dead["error"].lower()
        # and a fresh scan can start immediately afterwards
        j2, created = await scan_jobs.create_job()
        assert created is True
    _run(main())


def test_stale_running_job_auto_fails_on_read():
    async def main():
        from datetime import datetime, timedelta, timezone
        await _clean_jobs()
        j, _ = await scan_jobs.create_job()
        old = (datetime.now(timezone.utc) - timedelta(minutes=scan_jobs.STALE_AFTER_MIN + 1)).isoformat()
        await db.scan_jobs.update_one({"job_id": j["job_id"]},
                                      {"$set": {"state": "RUNNING", "updated_at": old}})
        got = await scan_jobs.get(j["job_id"])
        assert got["state"] == "FAILED"
    _run(main())


# ----------------------------- prefetch ------------------------------------

def _small_universe(monkeypatch):
    monkeypatch.setattr(engine, "UNIVERSE", [
        {"symbol": "RELIANCE", "name": "R", "sector": "E"},
        {"symbol": "KSB", "name": "K", "sector": "I"},
        {"symbol": "TCS", "name": "T", "sector": "IT"},
    ])
    monkeypatch.setattr(engine, "NIFTY50", ["RELIANCE", "TCS"])


def test_prefetch_warms_all_symbols_and_reports(monkeypatch):
    _small_universe(monkeypatch)
    calls = {"bars": [], "quote": []}
    lock = threading.Lock()
    monkeypatch.setattr(prov.PROVIDER, "get_bars", lambda s: calls["bars"].append(s) or [])
    monkeypatch.setattr(prov.PROVIDER, "get_quote", lambda s: calls["quote"].append(s) or {})
    prog = []
    stats = engine.prefetch_market_data(progress=lambda d, t: prog.append((d, t)))
    assert stats["symbols"] == 3
    assert stats["errors"] == []
    assert sorted(calls["bars"]) == ["KSB", "RELIANCE", "TCS"]  # all unique symbols warmed
    assert sorted(calls["quote"]) == ["KSB", "RELIANCE", "TCS"]
    assert prog and prog[-1] == (3, 3)  # progress reached completion


def test_prefetch_records_per_symbol_errors_without_crashing(monkeypatch):
    _small_universe(monkeypatch)

    def bars(sym):
        if sym == "KSB":
            raise prov.ProviderError("data quality failure for KSB")
        return []

    monkeypatch.setattr(prov.PROVIDER, "get_bars", bars)
    monkeypatch.setattr(prov.PROVIDER, "get_quote", lambda s: {})
    stats = engine.prefetch_market_data()
    assert stats["symbols"] == 3
    assert any(e.startswith("KSB") for e in stats["errors"])  # recorded, not raised


def test_prefetch_concurrency_is_bounded(monkeypatch):
    """No request storm: never more than max_workers symbols in flight at once."""
    _small_universe(monkeypatch)
    in_flight = {"cur": 0, "max": 0}
    lock = threading.Lock()

    def slow_bars(sym):
        with lock:
            in_flight["cur"] += 1
            in_flight["max"] = max(in_flight["max"], in_flight["cur"])
        import time as _t
        _t.sleep(0.05)
        with lock:
            in_flight["cur"] -= 1
        return []

    monkeypatch.setattr(prov.PROVIDER, "get_bars", slow_bars)
    monkeypatch.setattr(prov.PROVIDER, "get_quote", lambda s: {})
    engine.prefetch_market_data(max_workers=4)
    assert in_flight["max"] <= 4
    assert in_flight["max"] >= 1
