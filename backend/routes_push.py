"""Push notifications via the Expo Push Service (https://exp.host).

POST /api/register-push stores a user's Expo push token; send_push() delivers
server-side alert notifications. Push is an additional delivery channel only —
the in-app alert engine is untouched, and pushes NEVER place or modify orders.

Needs a native build with an EAS projectId (run `eas init`) plus FCM / APNs
credentials uploaded to that Expo project. EXPO_ACCESS_TOKEN is optional and
only required when "Enhanced push security" is enabled on the Expo project.
"""

import logging
import os
from datetime import datetime, timezone

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from db import db

logger = logging.getLogger("swing-os")

EXPO_PUSH_URL = "https://exp.host/--/api/v2/push/send"
EXPO_ACCESS_TOKEN = os.environ.get("EXPO_ACCESS_TOKEN")

router = APIRouter(prefix="/api", tags=["push"])


class RegisterPushBody(BaseModel):
    user_id: str
    platform: str  # "android" | "ios"
    device_token: str  # ExponentPushToken[...]


@router.post("/register-push", status_code=201)
async def register_push(body: RegisterPushBody):
    if not body.device_token.startswith(("ExponentPushToken[", "ExpoPushToken[")):
        raise HTTPException(400, "Expected an Expo push token")
    await db.push_tokens.update_one(
        {"device_token": body.device_token},
        {"$set": {**body.model_dump(), "updated_at": datetime.now(timezone.utc).isoformat()}},
        upsert=True,
    )
    return {"status": "registered"}


async def send_push(recipients: list[str], data: dict, idempotency_key: str | None = None) -> None:
    """data must include title + message. recipients are user ids."""
    if not recipients:
        return
    if "title" not in data or "message" not in data:
        raise ValueError("data must include title and message")
    tokens = [
        t["device_token"]
        async for t in db.push_tokens.find({"user_id": {"$in": recipients}}, {"device_token": 1})
    ]
    if not tokens:
        return
    extra = {k: v for k, v in data.items() if k not in ("title", "message")}
    messages = [
        {"to": tok, "title": data["title"], "body": data["message"], "data": extra, "sound": "default"}
        for tok in tokens
    ]
    headers = {"Content-Type": "application/json"}
    if EXPO_ACCESS_TOKEN:
        headers["Authorization"] = f"Bearer {EXPO_ACCESS_TOKEN}"
    async with httpx.AsyncClient(timeout=10.0) as client:
        for i in range(0, len(messages), 100):  # Expo accepts max 100 per request
            batch = messages[i : i + 100]
            resp = await client.post(EXPO_PUSH_URL, json=batch, headers=headers)
            if resp.status_code >= 500:
                raise HTTPException(502, "Push provider unavailable")
            resp.raise_for_status()
            # Drop tokens Expo reports as no longer registered.
            for msg, ticket in zip(batch, resp.json().get("data", [])):
                if ticket.get("details", {}).get("error") == "DeviceNotRegistered":
                    await db.push_tokens.delete_one({"device_token": msg["to"]})
