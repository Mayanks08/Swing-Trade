"""Groww post-launch connect/reconnect — targeted tests.

Covers: credential save/update/delete, user isolation, authentication,
401/403 handling, DEMO fallback, LIVE verification gate, credential masking,
and no-secret-leakage. All Groww HTTP and Mongo access are mocked.
"""

import asyncio
from types import SimpleNamespace

import pytest

import provider as prov
import routes_groww as rg
from provider import GrowwV1Provider, ProviderError

FAKE_USER_A = {"_id": "00000000000000000000000a", "email": "a@test.io", "role": "user"}
FAKE_USER_B = {"_id": "00000000000000000000000b", "email": "b@test.io", "role": "user"}

GOOD_QUOTE = {
    "symbol": "RELIANCE", "ltp": 2500.0, "open": 2490.0, "prev_close": 2480.0,
    "day_high": 2510.0, "day_low": 2470.0, "volume": 123456,
    "fresh": True, "integrity_issues": [],
}


class FakeColl:
    """Minimal async in-memory stand-in for the broker_credentials collection."""

    def __init__(self):
        self.docs: dict[str, dict] = {}

    async def update_one(self, filt, update, upsert=False):
        uid = filt["user_id"]
        doc = dict(self.docs.get(uid, {}))
        doc.update(update.get("$set", {}))
        for k in update.get("$unset", {}):
            doc.pop(k, None)
        if upsert and uid not in self.docs:
            doc.update(update.get("$setOnInsert", {}))
        self.docs[uid] = doc

    async def find_one(self, filt, sort=None):
        return self.docs.get(filt["user_id"])

    async def delete_one(self, filt):
        self.docs.pop(filt["user_id"], None)


@pytest.fixture()
def store(monkeypatch):
    coll = FakeColl()
    monkeypatch.setattr(rg, "db", SimpleNamespace(broker_credentials=coll))
    return coll


def run(coro):
    return asyncio.run(coro)


def _body(k, s):
    return rg.GrowwCredsBody(api_key=k, totp_secret=s)


# ---------------- masking / encryption / no-leakage ----------------

def test_encrypt_decrypt_roundtrip():
    token = rg.encrypt("super-secret-value")
    assert "super-secret-value" not in token
    assert rg.decrypt(token) == "super-secret-value"


def test_mask_key_never_reveals_full_secret():
    masked = rg.mask_key("eyJraWQiOiJaTUtjVXciLCJhbGciOiJFUzI1NiJ9.payload.sig")
    assert "payload" not in masked
    assert "…" in masked
    assert len(masked) < 20


# ---------------- verification gate (mocked Groww) ----------------

def _mock_all_pass(monkeypatch):
    monkeypatch.setattr(GrowwV1Provider, "_new_token", lambda self: "tok")
    monkeypatch.setattr(GrowwV1Provider, "_get", lambda self, path, params: {"status": "SUCCESS", "payload": {}})
    monkeypatch.setattr(GrowwV1Provider, "get_quote", lambda self, s: dict(GOOD_QUOTE))

    def fake_bars(self, s):
        self._inst_map = {"RELIANCE": "NSE-RELIANCE"}
        return [{"date": f"2026-01-{(i % 28) + 1:02d}", "open": 1, "high": 2, "low": 1, "close": 1.5, "volume": 10} for i in range(120)]

    monkeypatch.setattr(GrowwV1Provider, "get_bars", fake_bars)


def test_verify_full_gate_pass(monkeypatch):
    _mock_all_pass(monkeypatch)
    status, checks, err = rg.verify_credentials("k", "JBSWY3DPEHPK3PXP")
    assert status == "LIVE_VERIFIED" and err is None
    assert all(checks[k] for k in ("authentication", "live_ltp_quote", "ohlc_volume",
                                   "historical_candles", "instrument_mapping", "freshness_integrity"))


def test_auth_failure_is_error(monkeypatch):
    def boom(self):
        raise ProviderError("authentication failure (invalid credentials)")

    monkeypatch.setattr(GrowwV1Provider, "_new_token", boom)
    status, checks, err = rg.verify_credentials("bad", "bad")
    assert status == "ERROR" and checks["authentication"] is False
    assert "bad" not in (err or "")  # no credential material in error


def test_403_on_data_is_live_data_unavailable(monkeypatch):
    monkeypatch.setattr(GrowwV1Provider, "_new_token", lambda self: "tok")
    monkeypatch.setattr(GrowwV1Provider, "_get", lambda self, path, params: {"status": "SUCCESS", "payload": {}})

    def forbidden(self, s):
        raise ProviderError("authentication failure (expired/revoked credentials)")

    monkeypatch.setattr(GrowwV1Provider, "get_quote", forbidden)
    status, checks, err = rg.verify_credentials("k", "JBSWY3DPEHPK3PXP")
    assert status == "LIVE_DATA_UNAVAILABLE"
    assert checks["authentication"] is True  # auth alone never means LIVE
    assert err == rg.DATA_FORBIDDEN_MSG


def test_auth_success_alone_is_not_live_verified(monkeypatch):
    """Authentication PASS must never be enough for LIVE VERIFIED."""
    monkeypatch.setattr(GrowwV1Provider, "_new_token", lambda self: "tok")
    monkeypatch.setattr(GrowwV1Provider, "_get", lambda self, path, params: {"status": "SUCCESS", "payload": {}})
    monkeypatch.setattr(GrowwV1Provider, "get_quote", lambda self, s: {**GOOD_QUOTE, "fresh": False})
    monkeypatch.setattr(GrowwV1Provider, "get_bars", lambda self, s: (_ for _ in ()).throw(ProviderError("boom")))
    status, checks, err = rg.verify_credentials("k", "JBSWY3DPEHPK3PXP")
    assert status != "LIVE_VERIFIED"


# ---------------- save / update / delete / isolation / fallback ----------------

def test_connect_save_and_no_secret_leakage(store, monkeypatch):
    monkeypatch.setattr(rg, "verify_credentials", lambda k, s: ("LIVE_DATA_UNAVAILABLE", {"authentication": True}, rg.DATA_FORBIDDEN_MSG))
    activated = []
    monkeypatch.setattr(rg.prov, "activate_user_live", lambda k, s: activated.append(k))

    body = run(rg.connect(_body("test-key-1234567890", "test-secret-xyz"), FAKE_USER_A))
    assert body["status"] == "LIVE_DATA_UNAVAILABLE"
    assert "test-secret-xyz" not in str(body)  # secret never returned
    assert activated == []  # not LIVE_VERIFIED => DEMO pipeline stays (safe fallback)

    doc = store.docs[str(FAKE_USER_A["_id"])]
    assert "test-secret-xyz" not in str(doc)  # encrypted at rest
    assert "test-key-1234567890" not in str(doc)
    assert doc["api_key_masked"].startswith("test-k")
    assert rg.decrypt(doc["totp_secret_enc"]) == "test-secret-xyz"
    assert rg.decrypt(doc["api_key_enc"]) == "test-key-1234567890"


def test_live_verified_activates_pipeline(store, monkeypatch):
    monkeypatch.setattr(rg, "verify_credentials", lambda k, s: ("LIVE_VERIFIED", {"authentication": True}, None))
    activated = []
    monkeypatch.setattr(rg.prov, "activate_user_live", lambda k, s: activated.append((k, s)))

    body = run(rg.connect(_body("k2", "s2"), FAKE_USER_A))
    assert body["status"] == "LIVE_VERIFIED"
    assert activated == [("k2", "s2")]


def test_replace_credentials_updates(store, monkeypatch):
    monkeypatch.setattr(rg, "verify_credentials", lambda k, s: ("ERROR", {"authentication": False}, "nope"))
    run(rg.connect(_body("first-key-00000000", "first-secret"), FAKE_USER_A))
    run(rg.connect(_body("second-key-11111111", "second-secret"), FAKE_USER_A))
    doc = store.docs[str(FAKE_USER_A["_id"])]
    assert rg.decrypt(doc["api_key_enc"]) == "second-key-11111111"
    assert rg.decrypt(doc["totp_secret_enc"]) == "second-secret"


def test_user_isolation(store, monkeypatch):
    monkeypatch.setattr(rg, "verify_credentials", lambda k, s: ("LIVE_DATA_UNAVAILABLE", {"authentication": True}, "m"))
    run(rg.connect(_body("aaa-key-000000000", "aaa-secret"), FAKE_USER_A))

    # user B must not see user A's credentials/status
    body = run(rg.status(FAKE_USER_B))
    assert body["status"] == "NOT_CONFIGURED"
    assert "aaa" not in str(body)


def test_disconnect_deletes_and_resets(store, monkeypatch):
    monkeypatch.setattr(rg, "verify_credentials", lambda k, s: ("LIVE_VERIFIED", {"authentication": True}, None))
    monkeypatch.setattr(rg.prov, "activate_user_live", lambda k, s: None)
    resets = []
    monkeypatch.setattr(rg.prov, "reset_to_env", lambda: resets.append(1))

    run(rg.connect(_body("k3-000000000000", "s3"), FAKE_USER_A))
    body = run(rg.disconnect(FAKE_USER_A))
    assert body["status"] == "NOT_CONFIGURED"
    assert str(FAKE_USER_A["_id"]) not in store.docs
    assert resets == [1]  # live pipeline reverted after disconnect


def test_status_not_configured_default(store):
    body = run(rg.status(FAKE_USER_B))
    assert body["status"] == "NOT_CONFIGURED"


def test_hot_swap_and_reset_keep_safe_wrapper():
    """activate_user_live must preserve the safe-mode wrapper (DEMO fallback)."""
    original = prov.PROVIDER
    try:
        prov.activate_user_live("k", "s")
        assert isinstance(prov.PROVIDER, prov._SafeLiveProvider)
        assert isinstance(prov.PROVIDER._live, GrowwV1Provider)
        prov.reset_to_env()
        assert prov.PROVIDER is not None
    finally:
        prov.PROVIDER = original
        prov._HEALTH_CACHE.update(ts=0.0, value=None)
