import asyncio
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException

import ai
import engine
import provider as prov
import scan_jobs
from db import db
from scan_state import get_latest_async, persist_latest, set_latest
from security import current_user
from universe import UNIVERSE_MAP

router = APIRouter(prefix="/api", tags=["setups"])

# Keep references to in-flight scan tasks so they are not garbage-collected.
_SCAN_TASKS: set = set()


async def _execute_scan(job_id: str, use_ai: bool):
    """Run the full locked-strategy scan in the background, off the HTTP
    request path, then publish the result. Terminal states:
      COMPLETED              -> LIVE-verified fresh scan finished (GREEN/YELLOW/RED per result)
      DATA_FRESHNESS_FAILED  -> scan ran but live/fresh data could not be verified (RED, 0 executables)
      FAILED                 -> unexpected error (exact reason recorded)
    """
    try:
        loop = asyncio.get_running_loop()
        await scan_jobs.update(job_id, state="RUNNING", phase="FETCHING MARKET DATA", progress=2)
        # progress callback runs inside the prefetch worker thread — schedule
        # the Mongo update back onto the event loop, thread-safely
        await asyncio.to_thread(
            engine.prefetch_market_data,
            lambda d, t: asyncio.run_coroutine_threadsafe(
                scan_jobs.update(job_id, phase="FETCHING MARKET DATA", progress=2 + int(d / max(t, 1) * 48)),
                loop,
            ),
        )
        await scan_jobs.update(job_id, phase="RUNNING STRATEGY", progress=52)
        scan = await asyncio.to_thread(engine.run_scan)
        await scan_jobs.update(job_id, phase="FINALIZING", progress=92)
        if use_ai and scan["top_setups"]:
            try:
                await ai.enrich_setups(scan["top_setups"])
            except Exception:
                pass
        set_latest(scan)
        await persist_latest(scan)  # shared snapshot for every process/replica
        await _persist_scan(scan)
        feed = scan.get("data_feed", {})
        if not feed.get("executable_allowed"):
            # Live data freshness could not be verified -> RED, no executable BUY.
            await scan_jobs.update(
                job_id, state="DATA_FRESHNESS_FAILED", progress=100,
                result_created_at=scan.get("created_at"), summary=scan.get("summary"),
                error=feed.get("note") or "Live market data not verified — no executable setup.",
            )
        else:
            await scan_jobs.update(
                job_id, state="COMPLETED", progress=100,
                result_created_at=scan.get("created_at"), summary=scan.get("summary"),
            )
    except prov.ProviderError as e:
        # Market data could not be verified/collected — exact reason surfaced.
        await scan_jobs.update(job_id, state="DATA_FRESHNESS_FAILED", progress=100, error=str(e))
    except Exception as e:  # noqa: BLE001 - record the exact reason
        await scan_jobs.update(job_id, state="FAILED", progress=100, error=f"{type(e).__name__}: {e}")


async def _persist_scan(scan: dict):
    # audit history (trimmed)
    await db.scans.insert_one(
        {
            "created_at": scan["created_at"],
            "regime": scan["regime"],
            "summary": scan["summary"],
            "top_symbols": [s["symbol"] for s in scan["top_setups"]],
        }
    )
    # Global alerts for fresh BUY setups — deterministically de-duplicated.
    # Demo/simulated BUY alerts are NEVER emitted: only a LIVE-VERIFIED
    # executable scan may raise real BUY alerts.
    now = datetime.now(timezone.utc).isoformat()
    executable = scan.get("executable_allowed") and (scan.get("dashboard", {}).get("status") == "GREEN")
    for s in (scan["top_setups"] if executable else []):
        fingerprint = "|".join(str(s.get(k)) for k in ("symbol", "entry_low", "entry_high", "stop_loss", "t1", "t2"))
        await db.alerts.update_one(
            {"type": "new_setup", "scope": "global", "fingerprint": fingerprint},
            {
                "$setOnInsert": {
                    "scope": "global", "user_id": None, "severity": "success", "type": "new_setup",
                    "title": f"New BUY setup: {s['symbol']}",
                    "body": f"{s['name']} · Entry {s['entry_low']}-{s['entry_high']} · R:R 1:{s['rr']}",
                    "symbol": s["symbol"], "fingerprint": fingerprint, "created_at": now,
                }
            },
            upsert=True,
        )
    if not executable:
        # De-dupe NO-SETUP notices: only emit if none was raised in the last 30 min.
        from datetime import timedelta

        cutoff = (datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat()
        recent = await db.alerts.find_one({"type": "no_setup", "scope": "global", "created_at": {"$gte": cutoff}})
        if not recent:
            await db.alerts.insert_one(
                {
                    "scope": "global", "user_id": None, "severity": "warning", "type": "no_setup",
                    "title": "No executable setup",
                    "body": scan.get("no_setup_reason") or "No stock passed the full validation framework this scan.",
                    "symbol": None, "created_at": now,
                }
            )


@router.post("/scan/run")
async def scan_run(use_ai: bool = True, user: dict = Depends(current_user)):
    """Start a Fresh Scan as a background job and return immediately (HTTP 200)
    so the deployment gateway never times out. The app polls /scan/job/{id}
    until a terminal state; only then are the fresh results displayed. If a
    scan is already running, its job is returned (single-flight)."""
    job, created = await scan_jobs.create_job()
    if created:
        task = asyncio.create_task(_execute_scan(job["job_id"], use_ai))
        _SCAN_TASKS.add(task)
        task.add_done_callback(_SCAN_TASKS.discard)
    return {
        "job_id": job["job_id"],
        "state": job["state"],
        "status": "SCAN IN PROGRESS",
        "started_at": job["started_at"],
        "fresh": True,  # this is a genuine fresh scan, not a cached result
    }


@router.get("/scan/job/{job_id}")
async def scan_job(job_id: str, user: dict = Depends(current_user)):
    job = await scan_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Scan job not found")
    label = {
        "QUEUED": "SCAN STARTED",
        "RUNNING": "SCAN IN PROGRESS",
        "COMPLETED": "FRESH SCAN COMPLETED",
        "FAILED": "SCAN FAILED",
        "DATA_FRESHNESS_FAILED": "DATA FRESHNESS FAILED",
    }.get(job["state"], job["state"])
    return {**job, "status": label}


@router.get("/setups/top")
async def setups_top():
    latest = await get_latest_async()
    return {
        "created_at": latest.get("created_at"),
        "regime": latest.get("regime"),
        "summary": latest.get("summary", {}),
        "data_feed": latest.get("data_feed"),
        "dashboard": latest.get("dashboard"),
        "no_setup_reason": latest.get("no_setup_reason"),
        "top_setups": latest.get("top_setups", []),
    }


@router.get("/setups")
async def setups_all():
    latest = await get_latest_async()
    return {
        "candidates": latest.get("candidates", [])[:25],
        "monitoring": latest.get("monitoring", []),
        "filtered": latest.get("filtered", []),
        "no_setup_reason": latest.get("no_setup_reason"),
    }


@router.get("/setups/monitoring")
async def setups_monitoring():
    return {"monitoring": (await get_latest_async()).get("monitoring", [])}


@router.post("/stocks/analyze")
async def analyze_my_stock(body: dict, user: dict = Depends(current_user)):
    """ANALYZE MY STOCK — runs the EXACT same locked strategy + QC +
    reconciliation + final live check as the full-universe scanner on any
    user-entered NSE/BSE equity. No special treatment, no forced verdict."""
    import provider as prov

    query = (body or {}).get("symbol", "")
    sym, meta = await asyncio.to_thread(engine.resolve_symbol, query)
    if not sym:
        return {"result": {"symbol": query.strip().upper(), "verdict": "DATA VERIFICATION FAILED",
                           "blocker": "Not a valid NSE/BSE equity symbol."}, "audit": None}

    try:
        audit = await asyncio.to_thread(engine.full_audit, sym, meta)
    except prov.ProviderError as e:
        # Live data for this specific symbol could not be verified — surface the
        # exact missing/invalid field, never a generic crash or substituted data.
        return {"result": {"symbol": sym, "verdict": "DATA VERIFICATION FAILED",
                           "blocker": f"Live market data could not be verified for {sym}: {e}"},
                "audit": None}
    except Exception as e:
        return {"result": {"symbol": sym, "verdict": "DATA VERIFICATION FAILED",
                           "blocker": f"Market data unavailable ({type(e).__name__})."}, "audit": None}

    pstatus = prov.status_payload()
    live = pstatus["executable_allowed"]
    a = audit["analysis"]
    setup = audit["setup"]
    gate = audit["decision_gate"]
    gate_fails = [g["step"] for g in gate if g["status"] == "FAIL"]
    gate_ok = not gate_fails
    fresh = a["quote"].get("fresh")

    if not live:
        verdict, blocker = "DATA VERIFICATION FAILED", "Live Groww market data not verified — connect Groww (LIVE VERIFIED) in Settings to analyze real setups."
    elif not fresh:
        verdict, blocker = "DATA VERIFICATION FAILED", "Live data stale/incomplete — cannot verify."
    elif setup["final_status"] == "BUY" and gate_ok:
        verdict, blocker = "EXECUTABLE", None
    elif setup["final_status"] == "WAIT":
        verdict, blocker = "MONITORING", (gate_fails[0] if gate_fails else "Awaiting entry trigger")
    elif setup["final_status"] == "REJECT":
        verdict, blocker = "REJECTED", (audit["first_pass"]["hard_rejects"][:1] or ["Rejected by validation framework"])[0]
    else:
        verdict, blocker = "NO TRADE", (gate_fails[0] if gate_fails else "No executable setup currently.")

    result = {
        "symbol": sym, "name": a["name"], "verdict": verdict, "blocker": blocker,
        "cmp": a["cmp"], "entry_low": setup["entry_low"], "entry_high": setup["entry_high"],
        "stop_loss": setup["stop_loss"], "t1": setup["t1"], "t2": setup["t2"], "rr": setup["rr"],
        "holding_period": "3-15 trading sessions",
        "ema20": a["ema20"], "extension": a["extension"], "gap": a["gap"], "rsi14": a["rsi14"],
        "in_nifty200": a["in_nifty200"], "regime": a["regime"], "sector": a["sector"],
        "sector_strength": a["sector_strength"], "reversal_risk": a["reversal_risk"],
        "why": setup["why_selected"],
        "data": {"provider": pstatus["provider"], "mode": pstatus["mode"], "label": pstatus["label"],
                 "timestamp": a["quote"].get("timestamp"), "fresh": fresh},
    }

    # Audit history (user-scoped).
    await db.user_stock_analyses.insert_one({
        "user_id": str(user["_id"]), "symbol": sym,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data_timestamp": a["quote"].get("timestamp"), "provider": pstatus["provider"], "mode": pstatus["mode"],
        "first_pass": audit["first_pass"]["decision"], "second_pass": audit["second_pass"]["decision"],
        "reconciliation": audit["reconciliation"]["final_decision"],
        "verdict": verdict, "blocker": blocker,
        "regime": a["regime"], "sector_strength": a["sector_strength"],
    })

    return {"result": result, "audit": audit}


@router.get("/stocks/analyze/history")
async def analyze_history(user: dict = Depends(current_user)):
    cur = db.user_stock_analyses.find({"user_id": str(user["_id"])}).sort("created_at", -1).limit(30)
    items = []
    async for d in cur:
        d["id"] = str(d.pop("_id"))
        items.append(d)
    return {"items": items}


@router.get("/stocks/{symbol}")
async def stock_detail(symbol: str):
    symbol = symbol.upper()
    if symbol not in UNIVERSE_MAP:
        raise HTTPException(404, "Symbol not in eligible universe")
    audit = await asyncio.to_thread(engine.full_audit, symbol)
    a = audit["analysis"]
    return {
        "setup": audit["setup"],
        "analysis": {
            "symbol": a["symbol"], "name": a["name"], "sector": a["sector"],
            "cmp": a["cmp"], "open": a["open"], "prev_close": a["prev_close"],
            "day_high": a["day_high"], "day_low": a["day_low"],
            "ema20": a["ema20"], "dma50": a["dma50"], "dma100": a["dma100"], "dma200": a["dma200"],
            "rsi14": a["rsi14"], "atr14": a["atr14"], "atr_pct": a["atr_pct"],
            "extension": a["extension"], "gap": a["gap"], "vol_ratio": a["vol_ratio"],
            "avg_turnover_cr": a["avg_turnover_cr"], "rs_vs_nifty": a["rs_vs_nifty"],
            "dist_from_high": a["dist_from_high"], "dist_from_dma50": a["dist_from_dma50"],
            "dist_from_dma200": a["dist_from_dma200"], "breakout": a["breakout"],
            "reversal_risk": a["reversal_risk"], "sector_strength": a["sector_strength"],
            "regime": a["regime"], "series": a["series"], "in_nifty200": a["in_nifty200"],
            "quote": a["quote"], "candles": a.get("candles", []), "patterns": a.get("patterns", []),
        },
        "news": a["qualitative"]["news"],
        "fundamentals": a["qualitative"]["fundamentals"],
        "patterns": a.get("patterns", []),
        "catalysts": engine.catalyst_window(symbol),
    }


@router.post("/backtest/run")
async def backtest_run(body: dict | None = None, user: dict = Depends(current_user)):
    import backtest

    symbols = (body or {}).get("symbols")
    hold_max = int((body or {}).get("hold_max", 15))
    return await asyncio.to_thread(backtest.run_backtest, symbols, hold_max)


@router.post("/execution/{symbol}/revalidate")
async def execution_revalidate(symbol: str, user: dict = Depends(current_user)):
    """Final execution firewall — re-run the gate against the freshest data
    immediately before a user acts (broker-screenshot step). Read-only; never
    places an order. Only a genuine material issue changes the verdict."""
    symbol = symbol.upper()
    if symbol not in UNIVERSE_MAP:
        raise HTTPException(404, "Symbol not in eligible universe")
    import provider as prov

    audit = await asyncio.to_thread(engine.full_audit, symbol)
    gate = audit["decision_gate"]
    fails = [g["step"] for g in gate if g["status"] == "FAIL"]
    exec_ok = prov.executable_allowed() and not fails
    return {
        "symbol": symbol,
        "verdict": "EXECUTABLE" if exec_ok else ("BLOCKED" if prov.executable_allowed() else "LIVE DATA REQUIRED"),
        "executable_allowed": prov.executable_allowed(),
        "blocking_reasons": fails,
        "cmp": audit["analysis"]["cmp"],
        "entry": [audit["setup"]["entry_low"], audit["setup"]["entry_high"]],
        "stop_loss": audit["setup"]["stop_loss"],
        "rr": audit["setup"]["rr"],
        "reversal_risk": audit["analysis"]["reversal_risk"],
        "final_status": audit["setup"]["final_status"],
        "checked_at": audit["generated_at"],
        "note": "Read-only validation. The app never places, modifies or cancels orders.",
    }


@router.get("/stocks/{symbol}/audit")
async def stock_audit(symbol: str):
    symbol = symbol.upper()
    if symbol not in UNIVERSE_MAP:
        raise HTTPException(404, "Symbol not in eligible universe")
    return await asyncio.to_thread(engine.full_audit, symbol)
