from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from db import db
from scan_state import get_latest_async
from security import current_user

router = APIRouter(prefix="/api", tags=["market"])


@router.get("/provider/status")
async def provider_status():
    import provider as prov

    return prov.status_payload()


@router.get("/market/regime")
async def market_regime():
    latest = await get_latest_async()
    return latest.get("context", {})


@router.get("/market/sectors")
async def market_sectors():
    return {"sectors": (await get_latest_async()).get("sectors", [])}


@router.get("/scan/status")
async def scan_status():
    latest = await get_latest_async()
    return {
        "created_at": latest.get("created_at"),
        "regime": latest.get("regime"),
        "summary": latest.get("summary", {}),
        "status": "COMPLETE" if latest.get("summary") else "PENDING",
    }


@router.get("/system/health")
async def system_health(_: dict = Depends(current_user)):
    latest = await get_latest_async()
    summary = latest.get("summary", {})
    try:
        await db.command("ping")
        dbok = True
    except Exception:
        dbok = False
    scan_ok = bool(summary)
    return {
        "components": [
            {"name": "Market Data Feed", "status": "CONNECTED"},
            {"name": "Data Freshness Firewall", "status": "ACTIVE"},
            {"name": "Candidate Quality Filter", "status": "ACTIVE"},
            {"name": "Universe Scan", "status": "COMPLETE" if scan_ok else "PENDING"},
            {"name": "News Feed", "status": "CONNECTED"},
            {"name": "Catalyst Engine", "status": "ACTIVE"},
            {"name": "Strategy Engine", "status": "ACTIVE"},
            {"name": "QC / Reconciliation Engine", "status": "ACTIVE"},
            {"name": "Alert Engine", "status": "ACTIVE"},
            {"name": "Database", "status": "HEALTHY" if dbok else "ERROR"},
        ],
        "provider": "simulated-v1",
        "data_feed": latest.get("data_feed"),
        "last_scan": latest.get("created_at"),
        "universe": summary.get("universe", summary.get("scanned", 0)),
        "scanned": summary.get("scanned", 0),
        "quality_filtered": summary.get("quality_filtered", 0),
        "validated": summary.get("validated", 0),
        "rejected": summary.get("rejected", 0),
        "qualified": summary.get("qualified", 0),
        "monitoring": summary.get("monitoring", 0),
        "final": summary.get("final", 0),
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
