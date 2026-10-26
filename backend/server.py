import asyncio
import logging

from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware

import engine
import scan_jobs
from db import db
from models import utcnow
from scan_state import persist_latest, set_latest
from security import ensure_indexes, hash_password
import routes_auth
import routes_groww
import routes_market
import routes_portfolio
import routes_push
import routes_setups

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("swing-os")

app = FastAPI(title="Indian Equity Swing Trading OS")

app.include_router(routes_auth.router)
app.include_router(routes_market.router)
app.include_router(routes_setups.router)
app.include_router(routes_portfolio.router)
app.include_router(routes_push.router)
app.include_router(routes_groww.router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/")
async def root():
    return {"service": "swing-os", "status": "ok"}


@app.get("/health")
async def health():
    """Deployment/load-balancer health probe (no /api prefix — infra calls this directly)."""
    return {"status": "ok"}


async def _seed_users():
    # Dev/test-only fixture: seeded ONLY when SEED_DEMO_USERS=1 is explicitly
    # set in the environment. Never runs in deployed production builds.
    import os

    if os.environ.get("SEED_DEMO_USERS", "").strip() != "1":
        return
    seeds = [
        {"email": "test@swing.os", "password": "Password123!", "role": "user", "name": "Test Trader"},
        {"email": "admin@swing.os", "password": "Admin123!", "role": "admin", "name": "Admin"},
    ]
    for s in seeds:
        existing = await db.users.find_one({"email": s["email"]})
        if not existing:
            await db.users.insert_one(
                {
                    "email": s["email"],
                    "name": s["name"],
                    "hashed_password": hash_password(s["password"]),
                    "role": s["role"],
                    "created_at": utcnow(),
                }
            )


async def _archive_demo_alerts():
    """One-time: move BUY-setup / position alerts that were raised from SIMULATED data
    (before LIVE gating existed) into alerts_demo_archive, and reset the position alert
    state so the first LIVE classification alerts again. Reversible (archived, not deleted)."""
    marker = "archive_demo_alerts_20261008"
    if await db.app_migrations.find_one({"_id": marker}):
        return
    q = {"type": {"$in": ["new_setup", "position_lifecycle"]}}
    moved = 0
    async for a in db.alerts.find(q):
        await db.alerts_demo_archive.replace_one({"_id": a["_id"]}, a, upsert=True)
        moved += 1
    await db.alerts.delete_many(q)
    await db.holdings.update_many({"last_alert_state": {"$ne": None}}, {"$set": {"last_alert_state": None}})
    await db.app_migrations.insert_one({"_id": marker, "moved": moved, "ran_at": utcnow()})
    logger.info("Archived %d demo-derived alerts", moved)


async def _initial_scan():
    try:
        scan = await asyncio.to_thread(engine.run_scan)
        set_latest(scan)
        await persist_latest(scan)  # shared snapshot for every process/replica
        now = scan["created_at"]
        # Same rule as routes_setups._persist_scan: BUY alerts only from a LIVE-VERIFIED,
        # executable (GREEN) scan. Demo/simulated setups never become alerts.
        executable = scan.get("executable_allowed") and (scan.get("dashboard", {}).get("status") == "GREEN")
        for st in (scan["top_setups"] if executable else []):
            fingerprint = "|".join(str(st.get(k)) for k in ("symbol", "entry_low", "entry_high", "stop_loss", "t1", "t2"))
            await db.alerts.update_one(
                {"type": "new_setup", "scope": "global", "fingerprint": fingerprint},
                {
                    "$setOnInsert": {
                        "scope": "global", "user_id": None, "severity": "success", "type": "new_setup",
                        "title": f"New BUY setup: {st['symbol']}",
                        "body": f"{st['name']} · Entry {st['entry_low']}-{st['entry_high']} · R:R 1:{st['rr']}",
                        "symbol": st["symbol"], "fingerprint": fingerprint, "created_at": now,
                    }
                },
                upsert=True,
            )
        logger.info("Initial scan complete: %s", scan["summary"])
    except Exception as e:  # pragma: no cover
        logger.exception("Initial scan failed: %s", e)


async def _monitor_loop():
    import asyncio as _a

    import monitoring

    while True:
        await _a.sleep(300)  # every 5 minutes (server-side, app-independent)
        try:
            await monitoring.refresh_all()
        except Exception as e:  # pragma: no cover
            logger.warning("monitor sweep failed: %s", e)


async def _load_stored_groww_credentials():
    """Re-arm the live pipeline after a restart using securely stored,
    previously LIVE-verified user credentials (no redeploy needed)."""
    doc = await db.broker_credentials.find_one({"status": "LIVE_VERIFIED"}, sort=[("updated_at", -1)])
    if not doc or not doc.get("totp_secret_enc"):  # old key+secret rows are not re-armed
        return
    try:
        import provider as prov
        import routes_groww

        prov.activate_user_live(
            routes_groww.decrypt(doc["api_key_enc"]),
            routes_groww.decrypt(doc["totp_secret_enc"]),
        )
        logger.info("Groww live pipeline re-armed from secure credential store")
    except Exception as e:
        logger.warning("Could not re-arm stored Groww credentials: %s", type(e).__name__)


@app.on_event("startup")
async def startup():
    import asyncio as _a

    await ensure_indexes()
    await db.broker_credentials.create_index("user_id", unique=True)
    await db.push_tokens.create_index("device_token", unique=True)
    await db.push_tokens.create_index("user_id")
    await scan_jobs.ensure_indexes()
    await scan_jobs.mark_interrupted()  # stale RUNNING jobs from a dead process
    await _seed_users()
    await _load_stored_groww_credentials()
    try:
        await _archive_demo_alerts()
    except Exception as e:  # pragma: no cover - never block startup
        logger.warning("demo alert archive failed: %s", e)
    await _initial_scan()
    _a.create_task(_monitor_loop())


@app.on_event("shutdown")
async def shutdown():
    from db import client

    client.close()
