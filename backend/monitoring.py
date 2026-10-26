"""Server-side continuous position monitoring: lifecycle classification,
de-duplicated alerts and an audit trail. Read-only — never places orders.
If live data is unavailable/stale it marks status accordingly and never
fabricates a HOLD/BUY/SELL conclusion.
"""

from datetime import datetime, timezone

import engine
import provider as prov
from db import db

SEV = {"HOLD": "info", "PROFIT BOOKING": "success", "TARGET REACHED": "success",
       "PROFIT PROTECTION": "warning", "CAUTION / REASSESS": "warning",
       "EXIT / SELL": "error", "STOP / INVALIDATION": "error", "BAD NEWS": "error"}


def classify(holding: dict, a: dict, cat: dict):
    cmp_ = a["cmp"]
    sl, tgt = holding.get("stop_loss"), holding.get("target")
    if sl and cmp_ <= sl:
        return "STOP / INVALIDATION", f"CMP {cmp_} breached structural stop {sl}."
    if cat.get("blocking"):
        return "EXIT / SELL", "Material unresolved negative catalyst detected."
    if tgt and cmp_ >= tgt:
        return "TARGET REACHED", f"CMP {cmp_} reached target {tgt}; book/trail."
    if a["dma200"] and cmp_ < a["dma200"] and not a["uptrend"]:
        return "EXIT / SELL", "Structural breakdown below 200 DMA; thesis invalidated."
    if a["reversal_risk"] == "HIGH" or a["extension"] > 7:
        return "PROFIT PROTECTION", f"High reversal risk; extension {a['extension']}%. Protect profit."
    if a["reversal_risk"] == "MEDIUM":
        return "PROFIT BOOKING", "Overhead supply building; watch for profit booking."
    if not a["uptrend"] or a["rsi14"] < 42:
        return "CAUTION / REASSESS", "Momentum weakening; reassess thesis (not an automatic exit)."
    return "HOLD", "Thesis intact; trend and structure holding."


async def _emit_alert(user_id, holding, state, reason):
    sev = SEV.get(state, "info")
    await db.alerts.insert_one({
        "scope": "user", "user_id": user_id, "severity": sev, "type": "position_lifecycle",
        "title": f"{state}: {holding['symbol']}", "body": reason, "symbol": holding["symbol"],
        "position_id": str(holding["_id"]), "price_at_trigger": None,
        "prev_state": holding.get("last_alert_state"), "state": state,
        "created_at": datetime.now(timezone.utc).isoformat(),
    })
    # Push notification is a best-effort extra channel — it never blocks the
    # alert lifecycle and never places or modifies orders.
    try:
        from routes_push import send_push

        await send_push(
            recipients=[str(user_id)],
            data={
                "title": f"{state}: {holding['symbol']}",
                "message": reason,
                "action_url": "/(tabs)/alerts",
            },
        )
    except Exception:
        pass


async def _audit(user_id, holding, a, state, reason, pstatus):
    await db.audit_logs.insert_one({
        "user_id": user_id, "symbol": holding["symbol"], "position_id": str(holding["_id"]),
        "decision": state, "reason": reason,
        "data_timestamp": a["quote"].get("timestamp"), "provider_status": pstatus["mode"],
        "inputs": {"cmp": a["cmp"], "ema20": a["ema20"], "rsi14": a["rsi14"], "atr14": a["atr14"],
                   "extension": a["extension"], "reversal_risk": a["reversal_risk"]},
        "created_at": datetime.now(timezone.utc).isoformat(),
    })


async def refresh_positions(user_id: str, mode: str = "live", ctx=None):
    cur = db.holdings.find({"user_id": user_id, "mode": mode, "deleted_at": None})
    holdings = [h async for h in cur]
    if not holdings:
        return []
    pstatus = prov.status_payload()
    live_ok = pstatus["mode"] == "LIVE"
    ctx = ctx or engine.build_context()
    out = []
    for h in holdings:
        try:
            a = engine.analyze_stock(h["symbol"], ctx, use_live=True)
            cat = engine.catalyst_window(h["symbol"])
        except Exception:
            out.append({"id": str(h["_id"]), "symbol": h["symbol"], "name": h.get("name"),
                        "status": "DATA UNAVAILABLE", "reason": "Live/market data unavailable — no conclusion.",
                        "data_status": pstatus["mode"]})
            continue
        if not a["quote"].get("fresh"):
            out.append({"id": str(h["_id"]), "symbol": h["symbol"], "name": h.get("name"),
                        "status": "DATA STALE", "reason": "Feed stale — monitoring paused, no fake conclusion.",
                        "data_status": pstatus["mode"]})
            continue
        state, reason = classify(h, a, cat)
        # Alerts + push only from LIVE data: a SIMULATED/DEMO price must never raise a
        # HOLD/EXIT/STOP notification (the state is re-evaluated once the feed is LIVE).
        if live_ok and state != h.get("last_alert_state"):
            await _emit_alert(user_id, h, state, reason)
            await _audit(user_id, h, a, state, reason, pstatus)
            await db.holdings.update_one({"_id": h["_id"]}, {"$set": {"last_alert_state": state}})
        inv = h["quantity"] * h["buy_price"]
        pnl = h["quantity"] * a["cmp"] - inv
        out.append({
            "id": str(h["_id"]), "symbol": h["symbol"], "name": h["name"], "sector": h["sector"],
            "quantity": h["quantity"], "buy_price": h["buy_price"], "cmp": a["cmp"],
            "invested": round(inv, 2), "pnl": round(pnl, 2),
            "pnl_pct": round(pnl / inv * 100, 2) if inv else 0,
            "status": state, "reason": reason, "rsi14": a["rsi14"], "extension": a["extension"],
            "reversal_risk": a["reversal_risk"], "data_status": pstatus["mode"],
            "executable_context": live_ok,
        })
    return out


async def refresh_all():
    """Background sweep across all users' active positions (both modes)."""
    users = await db.holdings.distinct("user_id", {"deleted_at": None})
    if not users:
        return
    ctx = engine.build_context()
    for uid in users:
        for mode in ("live", "paper"):
            try:
                await refresh_positions(uid, mode, ctx)
            except Exception:
                continue
