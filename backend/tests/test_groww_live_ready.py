"""Groww live-readiness tests — mocked HTTP; no live Groww calls.

Verifies: current official /v1/historical/candles endpoint usage (the old
candle/range endpoint is deprecated), chunked fetching within the 180-day
limit, the supported auth modes (direct token / key+TOTP; key+secret was removed),
instrument-mapping validation gating LIVE status, and safe failure on
expired/revoked direct tokens.
"""

import base64
from datetime import datetime, timedelta, timezone

import pytest

import provider as prov
from provider import GrowwV1Provider, ProviderError, SimulatedProvider


def _candles(days_ago_list, base=100.0):
    out = []
    today = datetime.now(prov.IST).date()
    for d in days_ago_list:
        date = (today - timedelta(days=d)).isoformat()
        out.append([f"{date}T09:15:00", base, base + 2, base - 2, base + 1, 100000, None])
    return out


def _bars_provider(monkeypatch):
    g = GrowwV1Provider("k", "JBSWY3DPEHPK3PXP")
    monkeypatch.setattr(g, "_ensure_instruments", lambda: g._inst_map.update({"RELIANCE": "NSE-RELIANCE"}))
    return g


def test_get_bars_uses_current_candles_endpoint(monkeypatch):
    g = _bars_provider(monkeypatch)
    calls = []

    def fake_get(path, params):
        calls.append((path, params))
        chunk = len(calls) - 1
        return {"status": "SUCCESS", "payload": {"candles": _candles([5 * chunk + i for i in range(5, 0, -1)])}}

    monkeypatch.setattr(g, "_get", fake_get)
    bars = g.get_bars("RELIANCE")

    assert calls, "no API calls made"
    for path, params in calls:
        assert path == "/v1/historical/candles"  # NOT deprecated /candle/range
        assert params["candle_interval"] == "1day"
        assert params["groww_symbol"] == "NSE-RELIANCE"
        assert params["segment"] == "CASH" and params["exchange"] == "NSE"
        fmt = "%Y-%m-%d %H:%M:%S"
        span = datetime.strptime(params["end_time"], fmt) - datetime.strptime(params["start_time"], fmt)
        assert span.days <= 180  # every chunk stays within Groww's per-request limit
    # adaptive fetch: 5 valid per chunk never reaches the 100-valid threshold,
    # so it must stop at the hard budget — never an unbounded request storm
    assert 1 <= len(calls) <= prov.MAX_HISTORY_CHUNKS
    dates = [b["date"] for b in bars]
    assert dates == sorted(dates) and len(dates) == len(set(dates))  # merged + de-duplicated
    assert len(bars) == 5 * len(calls)


def test_get_bars_rejects_unmapped_symbol(monkeypatch):
    g = _bars_provider(monkeypatch)
    monkeypatch.setattr(g, "_get", lambda *a: {"status": "SUCCESS", "payload": {"candles": []}})
    with pytest.raises(ProviderError):
        g.get_bars("NOT_A_STOCK")


def test_direct_access_token_mode(monkeypatch):
    g = GrowwV1Provider(access_token="user-token")
    monkeypatch.setattr(g, "_new_token", lambda: (_ for _ in ()).throw(AssertionError("must not self-refresh")))
    assert g._token_value() == "user-token"


def test_build_provider_direct_token(monkeypatch):
    monkeypatch.setenv("GROWW_ACCESS_TOKEN", "user-token")
    monkeypatch.delenv("GROWW_API_KEY", raising=False)
    monkeypatch.delenv("GROWW_TOTP_SECRET", raising=False)
    p = prov._build_provider()
    assert isinstance(p, prov._SafeLiveProvider)
    assert isinstance(p._live, GrowwV1Provider) and p._live._direct_token == "user-token"
    monkeypatch.delenv("GROWW_ACCESS_TOKEN", raising=False)


def test_totp_auth_mode(monkeypatch):
    secret = base64.b32encode(b"01234567890123456789").decode()
    g = GrowwV1Provider(api_key="k", totp_secret=secret)
    code = g._totp_code()
    assert len(code) == 6 and code.isdigit()

    posted = {}

    class Resp:
        status_code = 200

        def json(self):
            return {"token": "tok", "expiry": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()}

    def fake_post(url, headers=None, json=None, timeout=None):
        posted.update(json or {})
        return Resp()

    monkeypatch.setattr(prov.requests, "post", fake_post)
    assert g._new_token() == "tok"
    assert posted["key_type"] == "totp" and posted["totp"].isdigit()


def test_expired_direct_token_fails_safely(monkeypatch):
    g = GrowwV1Provider(access_token="expired-token")
    monkeypatch.setattr(g, "_new_token", lambda: (_ for _ in ()).throw(AssertionError("must not refresh")))
    monkeypatch.setattr("time.sleep", lambda *_: None)

    class Resp:
        status_code = 401

        def json(self):
            return {"status": "FAILURE", "error": {"message": "unauthorized"}}

    monkeypatch.setattr(prov.requests, "get", lambda *a, **k: Resp())
    with pytest.raises(ProviderError):
        g._get("/v1/live-data/ltp", {})
    # health() must surface FAILURE — never a stale/fake LIVE
    h = g.health()
    assert h["mode"] == "FAILURE" and h["verified"] is False


def test_health_requires_instrument_mapping(monkeypatch):
    g = GrowwV1Provider("k", "JBSWY3DPEHPK3PXP")
    monkeypatch.setattr(g, "_get", lambda *a: {"status": "SUCCESS", "payload": {"NSE_RELIANCE": 2500.0}})

    monkeypatch.setattr(g, "_ensure_instruments", lambda: (_ for _ in ()).throw(ProviderError("csv down")))
    assert g.health()["mode"] == "FAILURE"

    monkeypatch.setattr(g, "_ensure_instruments", lambda: g._inst_map.update({"OTHER": "NSE-OTHER"}))
    assert g.health()["mode"] == "DEGRADED"  # mapping validation failed

    monkeypatch.setattr(g, "_ensure_instruments", lambda: g._inst_map.update({"RELIANCE": "NSE-RELIANCE"}))
    h = g.health()
    assert h["mode"] == "LIVE" and h["verified"] is True


def test_simulated_still_default_without_credentials(monkeypatch):
    for var in ("GROWW_API_KEY", "GROWW_ACCESS_TOKEN", "GROWW_TOTP_SECRET"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("MARKET_PROVIDER", "auto")
    p = prov._build_provider()
    assert isinstance(p, SimulatedProvider) and prov.executable_allowed() is False


# --- live quote/candle parsing (official Groww response shapes) ---

def test_quote_parses_string_ohlc_and_volume_field(monkeypatch):
    """Groww quote ships ohlc as a pseudo-JSON string and volume as `volume`."""
    g = GrowwV1Provider("k", "JBSWY3DPEHPK3PXP")
    sample = {
        "status": "SUCCESS",
        "payload": {
            "last_price": 149.5,
            "ohlc": "{open: 149.50,high: 150.50,low: 148.50,close: 149.00}",
            "volume": 10000,
            "last_trade_time": 1633072800000,
        },
    }
    monkeypatch.setattr(g, "_get", lambda path, params: sample)
    q = g.get_quote("RELIANCE")
    assert q["open"] == 149.5 and q["day_high"] == 150.5 and q["day_low"] == 148.5
    assert q["prev_close"] == 149.0
    assert q["volume"] == 10000  # read from `volume`, not total_quantity_traded
    assert q["ltp"] == 149.5 and q["integrity_issues"] == [] and q["fresh"] is True


def test_get_bars_parses_7element_candles_with_null_oi(monkeypatch):
    """Current API candle = [ts, o, h, l, c, volume, oi]; oi null for equities."""
    g = GrowwV1Provider("k", "JBSWY3DPEHPK3PXP")
    monkeypatch.setattr(g, "_ensure_instruments", lambda: g._inst_map.update({"RELIANCE": "NSE-RELIANCE"}))
    made = {"n": 0}

    def fake_get(path, params):
        made["n"] += 1
        chunk = made["n"] - 1
        candles = [
            [f"2026-0{(chunk % 9) + 1}-{(i % 27) + 1:02d}T00:00:00", 100.0 + i, 102.0 + i, 99.0 + i, 101.0 + i, 500000 + i, None]
            for i in range(1, 6)
        ]
        return {"status": "SUCCESS", "payload": {"candles": candles}}

    monkeypatch.setattr(g, "_get", fake_get)
    bars = g.get_bars("RELIANCE")
    assert 1 <= made["n"] <= 6  # adaptive budget; 5 valid/chunk never reaches 100
    assert len(bars) == 5 * made["n"]
    assert all(isinstance(b["volume"], int) for b in bars)  # null OI ignored, volume int
    assert all(b["high"] >= b["low"] for b in bars)


def test_get_bars_null_volume_is_zero_not_crash(monkeypatch):
    g = GrowwV1Provider("k", "JBSWY3DPEHPK3PXP")
    monkeypatch.setattr(g, "_ensure_instruments", lambda: g._inst_map.update({"WIPRO": "NSE-WIPRO"}))
    monkeypatch.setattr(g, "_get", lambda path, params: {
        "status": "SUCCESS",
        "payload": {"candles": [["2026-01-15T00:00:00", 10.0, 11.0, 9.5, 10.5, None, None]]},
    })
    bars = g.get_bars("WIPRO")
    assert bars[0]["volume"] == 0  # absence -> 0, never fabricated
