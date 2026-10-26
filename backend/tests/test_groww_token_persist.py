"""Persisted Groww access token: a restart / redeploy must reuse today's session
instead of logging in again (Groww allows 150 token requests per 24h)."""

from datetime import datetime, timedelta, timezone

import pytest

import provider as prov
from provider import GrowwV1Provider, ProviderError

KEY = "k-persist-unique"


class _Resp:
    def __init__(self, status, body=None):
        self.status_code = status
        self._body = body or {}
        self.headers = {}

    def json(self):
        return self._body


@pytest.fixture(autouse=True)
def _fresh_process_state():
    prov._TOKEN_CACHE.clear()
    prov._AUTH_COOLDOWN.clear()
    yield
    prov._TOKEN_CACHE.clear()
    prov._AUTH_COOLDOWN.clear()


@pytest.fixture()
def logins(monkeypatch):
    n = {"n": 0}

    def fake_post(*a, **k):
        n["n"] += 1
        return _Resp(200, {"token": f"tok-{n['n']}"})  # TOTP response: no expiry

    monkeypatch.setattr(prov.requests, "post", fake_post)
    return n


def _restart():
    """Simulate a new server process: in-memory caches are gone, the DB store remains."""
    prov._TOKEN_CACHE.clear()
    prov._AUTH_COOLDOWN.clear()


def test_token_is_persisted_encrypted(logins, _isolated_groww_token_store):
    tok = GrowwV1Provider(api_key=KEY, totp_secret="JBSWY3DPEHPK3PXP")._token_value()
    doc = _isolated_groww_token_store.docs[prov._key_hash(KEY)]
    assert tok == "tok-1" and "tok-1" not in str(doc)  # stored Fernet-encrypted, never plaintext
    assert datetime.fromisoformat(doc["expiry"]) == prov._next_token_rollover()


def test_restart_reuses_persisted_token_without_login(logins):
    GrowwV1Provider(api_key=KEY, totp_secret="JBSWY3DPEHPK3PXP")._token_value()
    _restart()
    assert GrowwV1Provider(api_key=KEY, totp_secret="JBSWY3DPEHPK3PXP")._token_value() == "tok-1"
    assert logins["n"] == 1  # the second process did NOT log in again


def test_expired_persisted_token_triggers_login(logins, _isolated_groww_token_store):
    GrowwV1Provider(api_key=KEY, totp_secret="JBSWY3DPEHPK3PXP")._token_value()
    doc = _isolated_groww_token_store.docs[prov._key_hash(KEY)]
    doc["expiry"] = (datetime.now(timezone.utc) + timedelta(minutes=2)).isoformat()  # inside 5-min margin
    _restart()
    assert GrowwV1Provider(api_key=KEY, totp_secret="JBSWY3DPEHPK3PXP")._token_value() == "tok-2"
    assert logins["n"] == 2


def test_rejected_login_clears_persisted_token(logins, monkeypatch, _isolated_groww_token_store):
    g = GrowwV1Provider(api_key=KEY, totp_secret="JBSWY3DPEHPK3PXP")
    g._token_value()
    assert _isolated_groww_token_store.docs
    monkeypatch.setattr(prov.requests, "post", lambda *a, **k: _Resp(401))
    g._token = None
    prov._TOKEN_CACHE.clear()
    _isolated_groww_token_store.docs.clear()  # force a real login attempt
    _isolated_groww_token_store.docs[prov._key_hash(KEY)] = {"_id": "x", "token_enc": "bad", "expiry": "bad"}
    with pytest.raises(ProviderError):
        g._new_token()
    assert prov._key_hash(KEY) not in _isolated_groww_token_store.docs


def test_store_failure_falls_back_to_normal_login(logins, monkeypatch):
    def broken():
        raise RuntimeError("mongo down")

    monkeypatch.setattr(prov, "_token_store", broken)
    assert GrowwV1Provider(api_key=KEY, totp_secret="JBSWY3DPEHPK3PXP")._token_value() == "tok-1"


@pytest.mark.parametrize("now_ist,expected_ist", [
    ("2026-10-08 05:00", "2026-10-08 06:00"),
    ("2026-10-08 06:00", "2026-10-09 06:00"),
    ("2026-10-08 12:30", "2026-10-09 06:00"),
])
def test_next_token_rollover_is_6am_ist(now_ist, expected_ist):
    ist = prov.IST
    now = datetime.strptime(now_ist, "%Y-%m-%d %H:%M").replace(tzinfo=ist)
    exp = datetime.strptime(expected_ist, "%Y-%m-%d %H:%M").replace(tzinfo=ist)
    assert prov._next_token_rollover(now) == exp


@pytest.mark.parametrize("now_ist,expiry_ist,usable", [
    # Token due at the upcoming 06:00 rollover: used until it actually expires
    # (a token minted at 05:56 would also expire at 06:00 -> no re-login loop).
    ("2026-10-09 05:30", "2026-10-09 06:00", True),
    ("2026-10-09 05:56", "2026-10-09 06:00", True),
    ("2026-10-09 06:00", "2026-10-09 06:00", False),
    # Any other expiry keeps the normal 5-minute refresh margin.
    ("2026-10-09 10:00", "2026-10-09 10:04", False),
    ("2026-10-09 10:00", "2026-10-09 10:06", True),
])
def test_token_usable_margin(now_ist, expiry_ist, usable):
    ist = prov.IST
    now = datetime.strptime(now_ist, "%Y-%m-%d %H:%M").replace(tzinfo=ist)
    exp = datetime.strptime(expiry_ist, "%Y-%m-%d %H:%M").replace(tzinfo=ist)
    assert prov._token_usable(exp, now) is usable


def test_login_just_before_rollover_is_reused(logins, monkeypatch):
    """05:56 IST, no 'expiry' in Groww's response: one login, then reuse until 06:00."""
    fake_now = datetime(2026, 10, 9, 5, 56, tzinfo=prov.IST)

    class _FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fake_now.astimezone(tz) if tz else fake_now.replace(tzinfo=None)

    monkeypatch.setattr(prov, "datetime", _FrozenDatetime)
    g = GrowwV1Provider(api_key=KEY + "-rollover", totp_secret="JBSWY3DPEHPK3PXP")
    for _ in range(10):
        g._token_value()
    assert logins["n"] == 1
