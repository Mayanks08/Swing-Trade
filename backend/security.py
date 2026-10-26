import hashlib
import os
import secrets
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt
from bson import ObjectId
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from db import db

JWT_SECRET = os.environ["JWT_SECRET"]
JWT_ALG = "HS256"
JWT_ISS = "swing-os-api"
JWT_AUD = "swing-os-app"
ACCESS_MINUTES = 60 * 12
REFRESH_DAYS = 30

bearer = HTTPBearer(auto_error=False)


def _now():
    return datetime.now(timezone.utc)


def hash_password(password: str) -> str:
    pw = password.encode("utf-8")[:72]
    return bcrypt.hashpw(pw, bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8")[:72], hashed.encode("utf-8"))
    except Exception:
        return False


def _token_hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _access_token(user: dict, session_id: str) -> str:
    issued = _now()
    payload = {
        "sub": str(user["_id"]),
        "sid": session_id,
        "role": user.get("role", "user"),
        "iss": JWT_ISS,
        "aud": JWT_AUD,
        "iat": issued,
        "exp": issued + timedelta(minutes=ACCESS_MINUTES),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALG)


async def make_token_pair(user: dict) -> dict:
    raw_refresh = secrets.token_urlsafe(48)
    session_id = str(ObjectId())
    await db.sessions.insert_one(
        {
            "_id": ObjectId(session_id),
            "user_id": user["_id"],
            "token_hash": _token_hash(raw_refresh),
            "expires_at": _now() + timedelta(days=REFRESH_DAYS),
            "revoked_at": None,
            "created_at": _now(),
        }
    )
    return {
        "access_token": _access_token(user, session_id),
        "refresh_token": raw_refresh,
        "token_type": "bearer",
        "expires_in": ACCESS_MINUTES * 60,
    }


def public_user(user: dict) -> dict:
    return {
        "id": str(user["_id"]),
        "email": user["email"],
        "name": user.get("name"),
        "role": user.get("role", "user"),
    }


async def rotate_refresh(raw_refresh: str) -> dict:
    session = await db.sessions.find_one({"token_hash": _token_hash(raw_refresh), "revoked_at": None})
    if not session or session["expires_at"] <= _now():
        raise HTTPException(401, "Invalid refresh token")
    user = await db.users.find_one({"_id": session["user_id"]})
    if not user:
        raise HTTPException(401, "Invalid refresh token")
    await db.sessions.update_one({"_id": session["_id"]}, {"$set": {"revoked_at": _now()}})
    return await make_token_pair(user)


async def current_user(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)) -> dict:
    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if not credentials:
        raise unauthorized
    try:
        p = jwt.decode(
            credentials.credentials,
            JWT_SECRET,
            algorithms=[JWT_ALG],
            issuer=JWT_ISS,
            audience=JWT_AUD,
            options={"require": ["sub", "sid", "exp", "iat"]},
        )
        uid, sid = ObjectId(p["sub"]), ObjectId(p["sid"])
    except (jwt.PyJWTError, KeyError, ValueError):
        raise unauthorized
    session = await db.sessions.find_one({"_id": sid, "user_id": uid, "revoked_at": None})
    if not session or session["expires_at"] <= _now():
        raise unauthorized
    user = await db.users.find_one({"_id": uid})
    if not user:
        raise unauthorized
    return user


async def admin_user(user: dict = Depends(current_user)) -> dict:
    if user.get("role") != "admin":
        raise HTTPException(403, "Admin role required")
    return user


async def logout_session(access_credentials: str, user: dict):
    try:
        p = jwt.decode(access_credentials, JWT_SECRET, algorithms=[JWT_ALG], options={"verify_exp": False, "verify_aud": False})
        sid = ObjectId(p["sid"])
    except (jwt.PyJWTError, KeyError, ValueError):
        return
    await db.sessions.update_one({"_id": sid, "user_id": user["_id"]}, {"$set": {"revoked_at": _now()}})


async def ensure_indexes():
    await db.users.create_index("email", unique=True)
    await db.sessions.create_index("token_hash", unique=True)
    await db.sessions.create_index("expires_at", expireAfterSeconds=0)
