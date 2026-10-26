from datetime import datetime, timezone

from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException

import engine
import indicators as ind
from db import db
from models import HoldingBody, SettingsBody
from security import current_user
from universe import UNIVERSE_MAP

router = APIRouter(prefix="/api", tags=["portfolio"])


def _uid(user: dict) -> str:
    return str(user["_id"])


# ---------------- Settings ----------------
@router.get("/settings")
async def get_settings(user: dict = Depends(current_user)):
    doc = await db.settings.find_one({"user_id": _uid(user)})
    base = SettingsBody().model_dump()
    if doc:
        base.update({k: v for k, v in doc.items() if k in base})
    return base


@router.put("/settings")
async def put_settings(body: SettingsBody, user: dict = Depends(current_user)):
    await db.settings.update_one(
        {"user_id": _uid(user)}, {"$set": {**body.model_dump(), "user_id": _uid(user)}}, upsert=True
    )
    return body.model_dump()


# ---------------- Holdings ----------------
@router.get("/portfolio/holdings")
async def list_holdings(mode: str = "live", user: dict = Depends(current_user)):
    cur = db.holdings.find({"user_id": _uid(user), "mode": mode, "deleted_at": None})
    out = []
    async for h in cur:
        h["id"] = str(h.pop("_id"))
        out.append(h)
    return {"holdings": out}


@router.post("/portfolio/holdings")
async def add_holding(body: HoldingBody, user: dict = Depends(current_user)):
    symbol = body.symbol.upper()
    if symbol not in UNIVERSE_MAP:
        raise HTTPException(400, "Symbol not in eligible universe")
    doc = {
        "user_id": _uid(user),
        "symbol": symbol,
        "name": UNIVERSE_MAP[symbol]["name"],
        "sector": UNIVERSE_MAP[symbol]["sector"],
        "quantity": body.quantity,
        "buy_price": body.buy_price,
        "buy_date": body.buy_date or datetime.now(timezone.utc).date().isoformat(),
        "mode": body.mode,
        "stop_loss": body.stop_loss,
        "target": body.target,
        "deleted_at": None,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    res = await db.holdings.insert_one(doc)
    doc["id"] = str(res.inserted_id)
    doc.pop("_id", None)
    return doc


@router.delete("/portfolio/holdings/{holding_id}")
async def delete_holding(holding_id: str, user: dict = Depends(current_user)):
    await db.holdings.update_one(
        {"_id": ObjectId(holding_id), "user_id": _uid(user)},
        {"$set": {"deleted_at": datetime.now(timezone.utc).isoformat()}},
    )
    return {"ok": True}


# ---------------- Summary + monitoring ----------------
@router.get("/portfolio/summary")
async def portfolio_summary(mode: str = "live", user: dict = Depends(current_user)):
    settings = await db.settings.find_one({"user_id": _uid(user)}) or {}
    capital = settings.get("total_capital", SettingsBody().total_capital)
    cur = db.holdings.find({"user_id": _uid(user), "mode": mode, "deleted_at": None})
    holdings = [h async for h in cur]
    invested = 0.0
    current = 0.0
    sector_exp: dict[str, float] = {}
    for h in holdings:
        q = engine.PROVIDER.get_quote(h["symbol"])
        cmp_ = q["ltp"]
        inv = h["quantity"] * h["buy_price"]
        val = h["quantity"] * cmp_
        invested += inv
        current += val
        sector_exp[h["sector"]] = sector_exp.get(h["sector"], 0) + val
    pnl = current - invested
    return {
        "mode": mode,
        "total_capital": capital,
        "invested": round(invested, 2),
        "current_value": round(current, 2),
        "available_capital": round(capital - invested, 2),
        "unrealized_pnl": round(pnl, 2),
        "unrealized_pnl_pct": round(pnl / invested * 100, 2) if invested else 0,
        "positions": len(holdings),
        "sector_exposure": [
            {"sector": k, "value": round(v, 2), "pct": round(v / current * 100, 1) if current else 0}
            for k, v in sorted(sector_exp.items(), key=lambda x: -x[1])
        ],
    }


@router.get("/portfolio/monitor")
async def portfolio_monitor(mode: str = "live", user: dict = Depends(current_user)):
    import monitoring

    positions = await monitoring.refresh_positions(_uid(user), mode)
    return {"positions": positions}


# ---------------- Position sizing ----------------
@router.get("/portfolio/position-size")
async def position_size(symbol: str, entry: float, stop: float, user: dict = Depends(current_user)):
    s = await db.settings.find_one({"user_id": _uid(user)}) or SettingsBody().model_dump()
    capital = s.get("total_capital", SettingsBody().total_capital)
    risk_pct = s.get("max_risk_per_trade_pct", SettingsBody().max_risk_per_trade_pct)
    sizing = ind.position_size(capital, risk_pct, entry, stop)
    cap_cap = capital * s.get("max_capital_per_trade_pct", 20) / 100
    if sizing["deploy_value"] > cap_cap:
        sizing["quantity"] = int(cap_cap // entry)
        sizing["deploy_value"] = round(sizing["quantity"] * entry, 2)
        sizing["capped_by"] = "max_capital_per_trade"
    return sizing


# ---------------- Alerts ----------------
@router.get("/alerts")
async def list_alerts(user: dict = Depends(current_user)):
    uid = _uid(user)
    cur = db.alerts.find({"$or": [{"scope": "global"}, {"user_id": uid}]}).sort("created_at", -1).limit(60)
    alerts = [a async for a in cur]
    read_ids = set()
    async for r in db.alert_reads.find({"user_id": uid}):
        read_ids.add(r["alert_id"])
    out = []
    for a in alerts:
        aid = str(a["_id"])
        out.append(
            {
                "id": aid,
                "severity": a.get("severity", "info"),
                "type": a.get("type"),
                "title": a.get("title"),
                "body": a.get("body"),
                "symbol": a.get("symbol"),
                "created_at": a.get("created_at"),
                "read": aid in read_ids,
            }
        )
    return {"alerts": out, "unread": sum(1 for a in out if not a["read"])}


@router.put("/alerts/{alert_id}/read")
async def read_alert(alert_id: str, user: dict = Depends(current_user)):
    await db.alert_reads.update_one(
        {"user_id": _uid(user), "alert_id": alert_id}, {"$set": {"ts": datetime.now(timezone.utc).isoformat()}}, upsert=True
    )
    return {"ok": True}


@router.post("/alerts/read-all")
async def read_all_alerts(user: dict = Depends(current_user)):
    uid = _uid(user)
    cur = db.alerts.find({"$or": [{"scope": "global"}, {"user_id": uid}]})
    async for a in cur:
        await db.alert_reads.update_one(
            {"user_id": uid, "alert_id": str(a["_id"])}, {"$set": {"ts": datetime.now(timezone.utc).isoformat()}}, upsert=True
        )
    return {"ok": True}
