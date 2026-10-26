import os
import time
import uuid

import pytest
import requests

BASE_URL = os.environ.get("EXPO_PUBLIC_BACKEND_URL") or "http://localhost:8001"
BASE_URL = BASE_URL.rstrip("/")


@pytest.fixture(scope="session")
def base_url():
    return BASE_URL


@pytest.fixture(scope="session")
def api():
    s = requests.Session()
    s.headers.update({"Content-Type": "application/json"})
    return s


def _login(api_s, email, password):
    r = api_s.post(f"{BASE_URL}/api/auth/login", json={"email": email, "password": password}, timeout=30)
    assert r.status_code == 200, f"login failed: {r.status_code} {r.text}"
    return r.json()


@pytest.fixture(scope="session")
def user_tokens(api):
    return _login(api, "test@swing.os", "Password123!")


@pytest.fixture(scope="session")
def admin_tokens(api):
    return _login(api, "admin@swing.os", "Admin123!")


@pytest.fixture()
def user_auth(user_tokens):
    return {"Authorization": f"Bearer {user_tokens['access_token']}"}


@pytest.fixture()
def admin_auth(admin_tokens):
    return {"Authorization": f"Bearer {admin_tokens['access_token']}"}


@pytest.fixture(scope="session")
def fresh_user(api):
    """Create a fresh signup user for isolation testing."""
    email = f"test_{uuid.uuid4().hex[:8]}@swing.os"
    r = api.post(
        f"{BASE_URL}/api/auth/signup",
        json={"email": email, "password": "Password123!", "name": "Fresh"},
        timeout=30,
    )
    assert r.status_code == 200, r.text
    data = r.json()
    data["email"] = email
    return data


class _MemTokenStore:
    """In-memory stand-in for provider's Mongo token store: unit tests never read or
    write real persisted Groww tokens, and each test starts empty."""

    def __init__(self):
        self.docs = {}

    def find_one(self, filt):
        return self.docs.get(filt["_id"])

    def replace_one(self, filt, doc, upsert=False):
        self.docs[filt["_id"]] = dict(doc)

    def delete_one(self, filt):
        self.docs.pop(filt["_id"], None)


@pytest.fixture(autouse=True)
def _isolated_groww_token_store(monkeypatch):
    try:
        import provider
    except Exception:  # API-only test environments
        yield None
        return
    store = _MemTokenStore()
    monkeypatch.setattr(provider, "_token_store", lambda: store)
    yield store
