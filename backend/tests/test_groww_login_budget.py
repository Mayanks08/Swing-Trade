"""Groww login budget: a data-endpoint 401/403 must never turn into a login storm
(Groww allows 150 token requests / 24h), and TOTP secrets are accepted in the
same forms pyotp accepts (unpadded, lowercase, spaced)."""

import time

import pytest

import provider as prov
from provider import GrowwV1Provider, ProviderError


class _Resp:
    def __init__(self, status, body=None, headers=None):
        self.status_code = status
        self._body = body or {}
        self.headers = headers or {}

    def json(self):
        return self._body


@pytest.fixture(autouse=True)
def _clean_shared_state(monkeypatch):
    prov._AUTH_COOLDOWN.clear()
    prov._TOKEN_CACHE.clear()
    monkeypatch.setattr(time, "sleep", lambda *_: None)


def _count_logins(monkeypatch, data_status):
    logins = {"n": 0}

    def fake_post(*a, **k):
        logins["n"] += 1
        return _Resp(200, {"token": f"tok{logins['n']}"})

    monkeypatch.setattr(prov.requests, "post", fake_post)
    monkeypatch.setattr(prov.requests, "get", lambda *a, **k: _Resp(data_status, {"status": "FAILURE"}))
    return logins


@pytest.mark.parametrize("code", [401, 403])
def test_data_forbidden_after_fresh_login_costs_one_login(monkeypatch, code):
    logins = _count_logins(monkeypatch, code)
    g = GrowwV1Provider(api_key="k-budget-1", totp_secret="JBSWY3DPEHPK3PXP")
    health = g.health()
    assert health["mode"] == "FAILURE" and "live data unavailable" in health["detail"]
    assert logins["n"] == 1
    # follow-up calls fail fast during the cooldown: no extra logins, no network
    for sym in ("RELIANCE", "TCS", "INFY"):
        with pytest.raises(ProviderError, match="live data unavailable"):
            g.get_quote(sym)
    assert logins["n"] == 1


def test_stale_token_reauths_once_then_stops(monkeypatch):
    logins = _count_logins(monkeypatch, 403)
    g = GrowwV1Provider(api_key="k-budget-2", totp_secret="JBSWY3DPEHPK3PXP")
    g._token, g._expiry, g._token_minted_at = "old", None, time.time() - 3600
    with pytest.raises(ProviderError, match="live data unavailable"):
        g.get_quote("RELIANCE")
    assert logins["n"] == 1  # one re-auth for the stale token, then stop


def test_stale_token_reauth_recovers(monkeypatch):
    logins = {"n": 0}

    def fake_post(*a, **k):
        logins["n"] += 1
        return _Resp(200, {"token": "new"})

    def fake_get(*a, headers=None, **k):
        if headers["Authorization"] == "Bearer old":
            return _Resp(401)
        return _Resp(200, {"status": "SUCCESS", "payload": {"last_price": 100, "volume": 10,
                                                            "ohlc": "{open: 99,high: 101,low: 98,close: 100}"}})

    monkeypatch.setattr(prov.requests, "post", fake_post)
    monkeypatch.setattr(prov.requests, "get", fake_get)
    g = GrowwV1Provider(api_key="k-budget-3", totp_secret="JBSWY3DPEHPK3PXP")
    g._token, g._expiry, g._token_minted_at = "old", None, time.time() - 3600
    assert g.get_quote("RELIANCE")["ltp"] == 100.0
    assert logins["n"] == 1


@pytest.mark.parametrize("code", [401, 403])
def test_rejected_login_backs_off_instead_of_retrying(monkeypatch, code):
    logins = {"n": 0}

    def fake_post(*a, **k):
        logins["n"] += 1
        return _Resp(code)

    monkeypatch.setattr(prov.requests, "post", fake_post)
    monkeypatch.setattr(prov.requests, "get", lambda *a, **k: _Resp(500))
    key = f"k-budget-reject-{code}"
    g = GrowwV1Provider(api_key=key, totp_secret="JBSWY3DPEHPK3PXP")
    health = g.health()
    assert health["mode"] == "FAILURE" and "authentication failure" in health["detail"]
    assert logins["n"] == 1
    # a scan's worth of requests, plus a fresh instance (re-verify / hot-swap): no further logins
    for sym in ("RELIANCE", "TCS", "INFY"):
        with pytest.raises(ProviderError, match="authentication failure"):
            g.get_quote(sym)
    with pytest.raises(ProviderError, match="authentication failure"):
        GrowwV1Provider(api_key=key, totp_secret="JBSWY3DPEHPK3PXP").get_quote("TCS")
    assert logins["n"] == 1

@pytest.mark.parametrize("secret", ["JBSWY3DPEHPK3PXP", "jbswy3dpehpk3pxp", "JBSW Y3DP EHPK 3PXP",
                                    "JBSWY3DPEHPK3PXPJBSW", "JBSWY3DPEHPK3PXPJBSWY3DPEH"])
def test_totp_secret_forms(monkeypatch, secret):
    monkeypatch.setattr(time, "time", lambda: 1_700_000_000)
    code = GrowwV1Provider(api_key="k", totp_secret=secret)._totp_code()
    assert len(code) == 6 and code.isdigit()


def test_totp_known_vector(monkeypatch):
    # RFC 6238 SHA-1 test secret "12345678901234567890" (base32 below), T=59 -> 287082 (6 digits of 94287082)
    monkeypatch.setattr(time, "time", lambda: 59)
    g = GrowwV1Provider(api_key="k", totp_secret="GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ")
    assert g._totp_code() == "287082"
