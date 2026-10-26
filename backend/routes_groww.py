"""Post-launch Groww connect / reconnect (per-user, secure).

Credentials travel app -> backend over HTTPS, are encrypted at rest with a
Fernet key derived from the server-side JWT secret, are user-isolated, and are
NEVER returned in responses, logs, errors or AI prompts. The LIVE VERIFIED
gate requires ALL checks to pass (auth alone is never enough); when live
market data is forbidden/unavailable the app stays in DEMO safe mode.
"""

import asyncio
import base64
import hashlib
import logging
import os
from datetime import datetime, timezone

from cryptography.fernet import Fernet
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

import provider as prov
from db import db
from provider import GrowwV1Provider, ProviderError
from security import current_user

logger = logging.getLogger("swing-os")
router = APIRouter(prefix="/api/groww", tags=["groww"])

# Status enum: NOT_CONFIGURED | CONNECTING | CONNECTED | LIVE_DATA_UNAVAILABLE | LIVE_VERIFIED | ERROR
STATUS_LABELS = {
    "NOT_CONFIGURED": "NOT CONFIGURED",
    "CONNECTING": "CONNECTING",
    "CONNECTED": "CONNECTED",
    "LIVE_DATA_UNAVAILABLE": "LIVE DATA UNAVAILABLE",
    "LIVE_VERIFIED": "LIVE VERIFIED",
    "ERROR": "ERROR",
}
DATA_FORBIDDEN_MSG = "Groww connected, but Live Market Data is not enabled."


# ---------------- encryption (server-side only) ----------------
def _fernet() -> Fernet:
    key = base64.urlsafe_b64encode(hashlib.sha256(os.environ["JWT_SECRET"].encode()).digest())
    return Fernet(key)


def encrypt(value: str) -> str:
    return _fernet().encrypt(value.encode()).decode()


def decrypt(token: str) -> str:
    return _fernet().decrypt(token.encode()).decode()


def mask_key(api_key: str) -> str:
    return f"{api_key[:6]}…{api_key[-4:]}" if len(api_key) > 12 else "••••••"


class GrowwCredsBody(BaseModel):
    api_key: str
    totp_secret: str


# ---------------- LIVE VERIFIED gate (sync, run in a thread) ----------------
def _is_forbidden(msg: str) -> bool:
    m = msg.lower()
    return "401" in msg or "403" in msg or "forbidden" in m or "authentication" in m or "authorisation" in m or "unauthorized" in m


def verify_credentials(api_key: str, totp_secret: str):
    """Full verification ladder. Returns (status, checks, error_message).
    Never includes credential material in any returned value."""
    checks: dict[str, bool] = {}
    g = GrowwV1Provider(api_key=api_key, totp_secret=totp_secret)

    # 1-2. Authenticate + validate credentials
    try:
        g._new_token()
        checks["authentication"] = True
    except ProviderError as e:
        checks["authentication"] = False
        return "ERROR", checks, f"Authentication failed ({e})"

    # 3. Account / permission probe
    try:
        g._get("/v1/user/detail", {})
        checks["account"] = True
    except ProviderError:
        checks["account"] = False

    # 4-5. Live LTP/quote + OHLC/volume
    quote = None
    try:
        quote = g.get_quote("RELIANCE")
        checks["live_ltp_quote"] = bool(quote.get("ltp")) and not quote.get("integrity_issues")
        checks["ohlc_volume"] = (
            quote.get("open", 0) > 0 and quote.get("day_high", 0) > 0
            and quote.get("day_low", 0) > 0 and quote.get("volume", 0) > 0
        )
    except ProviderError as e:
        checks["live_ltp_quote"] = False
        checks["ohlc_volume"] = False
        if _is_forbidden(str(e)):
            return "LIVE_DATA_UNAVAILABLE", checks, DATA_FORBIDDEN_MSG
        return "ERROR", checks, f"Live quote check failed ({e})"

    # 6. Current official historical-candle endpoint. PASS only when enough
    #    valid candles survive strict parsing (null/malformed rows are skipped,
    #    never fabricated); otherwise a clear DATA QUALITY failure.
    try:
        bars = g.get_bars("RELIANCE")
        meta = getattr(g, "_last_bars_meta", {}) or {}
        checks["historical_candles"] = len(bars) >= prov.MIN_VALID_BARS
        if not checks["historical_candles"]:
            return "ERROR", checks, (
                f"Historical data quality insufficient: {len(bars)} valid candles "
                f"(need >= {prov.MIN_VALID_BARS}; fetched {meta.get('fetched', '?')} rows in "
                f"{meta.get('requests', '?')} requests, skipped {meta.get('skipped', '?')} "
                f"null/malformed — none fabricated; stop reason: {meta.get('stop', '?')})."
            )
    except ProviderError as e:
        checks["historical_candles"] = False
        if _is_forbidden(str(e)):
            return "LIVE_DATA_UNAVAILABLE", checks, DATA_FORBIDDEN_MSG
        return "ERROR", checks, f"Historical candles check failed ({e})"

    # 7. NSE/BSE instrument mapping (populated by get_bars above)
    checks["instrument_mapping"] = "RELIANCE" in (g._inst_map or {})
    if not checks["instrument_mapping"]:
        return "ERROR", checks, "Instrument mapping validation failed."

    # 8. Timestamp freshness + integrity
    checks["freshness_integrity"] = bool(quote.get("fresh")) and not quote.get("integrity_issues")
    if not checks["freshness_integrity"]:
        return "ERROR", checks, "Data freshness/integrity validation failed."

    required = ("authentication", "live_ltp_quote", "ohlc_volume",
                "historical_candles", "instrument_mapping", "freshness_integrity")
    if all(checks.get(k) for k in required):
        return "LIVE_VERIFIED", checks, None
    return "ERROR", checks, "Verification incomplete — not all checks passed."


def _retry_after_iso(api_key: str):
    """When Groww auth for this key may be retried (ISO UTC), or None if not throttled."""
    until = prov.auth_cooldown_until(api_key)
    if until <= datetime.now(timezone.utc).timestamp():
        return None
    return datetime.fromtimestamp(until, timezone.utc).isoformat()


def _still_future(iso):
    try:
        return iso if iso and datetime.fromisoformat(iso) > datetime.now(timezone.utc) else None
    except ValueError:
        return None


# ---------------- routes ----------------
@router.post("/connect")
async def connect(body: GrowwCredsBody, user: dict = Depends(current_user)):
    """Connect / Replace credentials / Re-verify. Never echoes secrets back."""
    uid = str(user["_id"])
    api_key, totp_secret = body.api_key.strip(), body.totp_secret.strip()
    if not api_key or not totp_secret:
        raise HTTPException(400, "API Key and TOTP Secret are required")

    now = datetime.now(timezone.utc).isoformat()
    await db.broker_credentials.update_one(
        {"user_id": uid},
        {"$set": {"user_id": uid, "status": "CONNECTING", "updated_at": now},
         "$setOnInsert": {"created_at": now}},
        upsert=True,
    )

    status, checks, err = await asyncio.to_thread(verify_credentials, api_key, totp_secret)
    retry_after_at = _retry_after_iso(api_key)

    await db.broker_credentials.update_one(
        {"user_id": uid},
        {"$set": {
            "api_key_enc": encrypt(api_key),
            "totp_secret_enc": encrypt(totp_secret),
            "api_key_masked": mask_key(api_key),
            "status": status,
            "checks": checks,
            "last_error": err,
            "retry_after_at": retry_after_at,
            "connected_at": now,
            "updated_at": now,
        }, "$unset": {"api_secret_enc": ""}},  # drop any stored key+secret (approval) credential
        upsert=True,
    )

    if status == "LIVE_VERIFIED":
        prov.activate_user_live(api_key, totp_secret)
        logger.info("Groww LIVE pipeline activated for a user (credentials never logged)")
    elif status == "LIVE_DATA_UNAVAILABLE":
        logger.info("Groww connected but live market data not enabled for a user")

    return {"status": status, "label": STATUS_LABELS[status], "checks": checks,
            "message": err, "api_key_masked": mask_key(api_key), "retry_after_at": retry_after_at}


@router.get("/status")
async def status(user: dict = Depends(current_user)):
    uid = str(user["_id"])
    doc = await db.broker_credentials.find_one({"user_id": uid})
    ps = prov.status_payload()
    if not doc:
        return {"status": "NOT_CONFIGURED", "label": STATUS_LABELS["NOT_CONFIGURED"],
                "pipeline_mode": ps["mode"]}
    return {
        "status": doc["status"],
        "label": STATUS_LABELS.get(doc["status"], doc["status"]),
        "api_key_masked": doc.get("api_key_masked"),
        "checks": doc.get("checks"),
        "message": doc.get("last_error"),
        "retry_after_at": _still_future(doc.get("retry_after_at")),
        "connected_at": doc.get("connected_at"),
        "pipeline_mode": ps["mode"],
    }


@router.delete("/disconnect")
async def disconnect(user: dict = Depends(current_user)):
    uid = str(user["_id"])
    doc = await db.broker_credentials.find_one({"user_id": uid})
    await db.broker_credentials.delete_one({"user_id": uid})
    # If this user's credentials were powering the live pipeline, revert to env config.
    if doc and doc.get("status") == "LIVE_VERIFIED":
        prov.reset_to_env()
        logger.info("Groww live pipeline reverted to environment configuration")
    return {"ok": True, "status": "NOT_CONFIGURED"}
