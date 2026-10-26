from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pymongo.errors import DuplicateKeyError

from db import db
from models import LoginBody, RefreshBody, SignupBody, utcnow
from security import (
    current_user,
    hash_password,
    logout_session,
    make_token_pair,
    public_user,
    rotate_refresh,
)

router = APIRouter(prefix="/api/auth", tags=["auth"])
bearer = HTTPBearer(auto_error=False)


@router.post("/signup")
async def signup(body: SignupBody):
    email = body.email.lower().strip()
    if len(body.password) < 8:
        raise HTTPException(400, "Password must be at least 8 characters")
    doc = {
        "email": email,
        "name": body.name or email.split("@")[0],
        "hashed_password": hash_password(body.password),
        "role": "user",
        "created_at": utcnow(),
    }
    try:
        res = await db.users.insert_one(doc)
    except DuplicateKeyError:
        raise HTTPException(409, "Email already registered")
    doc["_id"] = res.inserted_id
    pair = await make_token_pair(doc)
    return {**pair, "user": public_user(doc)}


@router.post("/login")
async def login(body: LoginBody):
    from security import verify_password

    user = await db.users.find_one({"email": body.email.lower().strip()})
    if not user or not verify_password(body.password, user["hashed_password"]):
        raise HTTPException(401, "Incorrect email or password")
    pair = await make_token_pair(user)
    return {**pair, "user": public_user(user)}


@router.post("/refresh")
async def refresh(body: RefreshBody):
    return await rotate_refresh(body.refresh_token)


@router.post("/logout")
async def logout(
    user: dict = Depends(current_user),
    credentials: HTTPAuthorizationCredentials = Depends(bearer),
):
    if credentials:
        await logout_session(credentials.credentials, user)
    return {"ok": True}


@router.get("/me")
async def me(user: dict = Depends(current_user)):
    return {"user": public_user(user)}


@router.delete("/account")
async def delete_account(user: dict = Depends(current_user)):
    """Permanently delete the authenticated user's account and all personal data."""
    oid = user["_id"]
    uid = str(oid)
    # Purge all user-scoped data (user_id stored as str across app collections).
    await db.holdings.delete_many({"user_id": uid})
    await db.settings.delete_many({"user_id": uid})
    await db.alerts.delete_many({"scope": "user", "user_id": uid})
    await db.alert_reads.delete_many({"user_id": uid})
    await db.audit_logs.delete_many({"user_id": uid})
    # Sessions store user_id as ObjectId.
    await db.sessions.delete_many({"user_id": oid})
    await db.users.delete_one({"_id": oid})
    return {"ok": True}
