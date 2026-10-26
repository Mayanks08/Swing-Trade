"""Groww provider adapter tests — mocked HTTP; no live Groww calls.

Verifies: daily token refresh before expiry, missing/invalid
credentials stay in SIMULATED safe mode, and quote normalization + integrity.
"""

from datetime import datetime, timedelta, timezone

import pytest

import provider as prov
from provider import GrowwV1Provider, ProviderError, SimulatedProvider


def test_token_refreshes_before_daily_expiry(monkeypatch):
    g = GrowwV1Provider("k", "JBSWY3DPEHPK3PXP")
    calls = {"n": 0}

    def fake_new():
        calls["n"] += 1
        g._token = f"tok{calls['n']}"
        g._expiry = datetime.now(timezone.utc) + timedelta(hours=1)
        return g._token

    monkeypatch.setattr(g, "_new_token", fake_new)
    assert g._token_value() == "tok1"
    assert g._token_value() == "tok1"  # cached while valid
    g._expiry = datetime.now(timezone.utc) + timedelta(minutes=1)  # within 5-min window
    assert g._token_value() == "tok2"  # refreshed proactively


def test_missing_credentials_stay_simulated(monkeypatch):
    monkeypatch.delenv("GROWW_API_KEY", raising=False)
    monkeypatch.delenv("GROWW_TOTP_SECRET", raising=False)
    monkeypatch.setenv("MARKET_PROVIDER", "auto")
    p = prov._build_provider()
    assert isinstance(p, SimulatedProvider)
    assert p.kind == "SIMULATED"


def test_quote_normalization_and_integrity(monkeypatch):
    g = GrowwV1Provider("k", "JBSWY3DPEHPK3PXP")
    sample = {
        "status": "SUCCESS",
        "payload": {
            "last_price": 2500.5,
            "ohlc": {"open": 2480.0, "high": 2510.0, "low": 2470.0, "close": 2475.0},
            "total_quantity_traded": 1234567,
            "trade_timestamp": "2026-06-05T15:30:00+05:30",
        },
    }
    monkeypatch.setattr(g, "_get", lambda path, params: sample)
    q = g.get_quote("RELIANCE")
    assert q["ltp"] == 2500.5 and q["prev_close"] == 2475.0
    assert q["day_high"] == 2510.0 and q["day_low"] == 2470.0
    assert q["simulated"] is False and q["fresh"] is True and q["integrity_issues"] == []
    assert q["source"] == "groww-v1"

    bad = {"status": "SUCCESS", "payload": {"last_price": 9000, "ohlc": {"open": 100, "high": 110, "low": 90, "close": 95}}}
    monkeypatch.setattr(g, "_get", lambda path, params: bad)
    q2 = g.get_quote("RELIANCE")
    assert q2["integrity_issues"]  # LTP outside day range + impossible jump
    assert q2["fresh"] is False


def test_current_mode_simulated_without_groww():
    assert prov.PROVIDER.kind == "SIMULATED"
    assert prov.executable_allowed() is False


# ---------------- TOTP-only login ----------------
TOTP = "JBSWY3DPEHPK3PXP"


def test_key_plus_totp_env_selects_groww(monkeypatch):
    monkeypatch.setenv("MARKET_PROVIDER", "auto")
    monkeypatch.setenv("GROWW_API_KEY", "k-env")
    monkeypatch.setenv("GROWW_TOTP_SECRET", TOTP)
    monkeypatch.delenv("GROWW_ACCESS_TOKEN", raising=False)
    p = prov._build_provider()
    assert isinstance(p, prov._SafeLiveProvider) and p._live._totp_secret == TOTP


def test_login_always_sends_totp(monkeypatch):
    posted = []

    class _R:
        status_code = 200
        headers = {}

        def json(self):
            return {"token": "tok"}

    monkeypatch.setattr(prov, "load_persisted_token", lambda k: None)
    monkeypatch.setattr(prov, "persist_token", lambda *a, **k: None)
    monkeypatch.setattr(prov.requests, "post", lambda url, **k: posted.append(k["json"]) or _R())
    GrowwV1Provider("k-totp-only", TOTP)._new_token()
    assert len(posted) == 1
    assert set(posted[0]) == {"key_type", "totp"} and posted[0]["key_type"] == "totp"


@pytest.mark.parametrize("secret", ["", "not base32 !!"])
def test_missing_or_invalid_totp_never_calls_groww(monkeypatch, secret):
    calls = []
    monkeypatch.setattr(prov, "load_persisted_token", lambda k: None)
    monkeypatch.setattr(prov.requests, "post", lambda *a, **k: calls.append(1))
    with pytest.raises(ProviderError, match="authentication failure"):
        GrowwV1Provider("k-bad-totp-" + str(len(secret)), secret)._new_token()
    assert calls == []
