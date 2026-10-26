"""Root-cause regression for the production APK failures:

  Fresh Scan  -> generic "Request failed"
  Analyze KSB -> "DATA VERIFICATION FAILED — Market data unavailable (ValueError)"

Both shared ONE root cause: GrowwV1Provider.get_quote did unguarded float()/int()
conversions on the live quote payload. For a symbol like KSB whose Groww quote
carries a null / empty / non-numeric / float-string / thousands-separated field,
float(None)/float("N/A")/int("12345.0") raised a RAW ValueError. That ValueError
was not a ProviderError, so the safe wrapper did not catch it: it bubbled up and
(a) crashed the whole universe scan -> HTTP 500 -> "Request failed", and
(b) fell through Analyze's generic handler -> "Market data unavailable (ValueError)".

Fix (shared by BOTH flows, in the normalization layer): to_num/to_vol coerce every
field safely (never raise, never fabricate); a genuinely missing/invalid price
raises a PRECISE ProviderError naming the field; the safe wrapper only substitutes
SIMULATED data when the WHOLE feed is down (never per-symbol while LIVE); and the
scan skips (and records) any symbol whose live data cannot be verified.
"""

import time
from datetime import datetime, timedelta, timezone

import pytest

import engine
import provider as prov
from provider import GrowwV1Provider, ProviderError, to_num, to_vol


class _Resp:
    def __init__(self, status, body=None, headers=None):
        self.status_code = status
        self._body = body or {}
        self.headers = headers or {}

    def json(self):
        return self._body


@pytest.fixture(autouse=True)
def _clear_token_cache():
    prov._TOKEN_CACHE.clear()
    yield
    prov._TOKEN_CACHE.clear()


def _quote_provider(monkeypatch, payload):
    g = GrowwV1Provider("k", "JBSWY3DPEHPK3PXP")
    monkeypatch.setattr(g, "_get", lambda path, params: {"status": "SUCCESS", "payload": payload})
    return g


# ----------------------------- shared coercers -----------------------------

@pytest.mark.parametrize("raw,expected", [
    (None, None), (True, None), (False, None),
    ("", None), ("   ", None), ("-", None), ("--", None),
    ("N/A", None), ("na", None), ("null", None), ("None", None), ("nan", None),
    ("inf", None), ("-inf", None), (float("nan"), None), (float("inf"), None),
    (100, 100.0), (100.5, 100.5), (0, 0.0),
    ("100", 100.0), ("100.50", 100.5), ("0", 0.0),
    ("2,500.50", 2500.5), (" 1,23,456.75 ", 123456.75), ("1 234", 1234.0),
    ("abc", None), ("12x", None), ("1,2,3.4.5", None),
])
def test_to_num_never_raises_and_normalizes(raw, expected):
    assert to_num(raw) == expected


@pytest.mark.parametrize("raw,expected", [
    (None, 0), ("", 0), ("-", 0), ("N/A", 0), (-5, 0), (-2.5, 0),
    (123, 123), (123.0, 123), ("123", 123), ("123.0", 123),
    ("1,234", 1234), ("12345.9", 12345), (True, 0), ("abc", 0),
])
def test_to_vol_never_raises_non_negative_int(raw, expected):
    assert to_vol(raw) == expected


# ----------------------------- get_quote parsing ---------------------------

def test_quote_parses_numeric_strings_and_commas(monkeypatch):
    g = _quote_provider(monkeypatch, {
        "last_price": "2,500.50",
        "ohlc": {"open": "2,490.00", "high": "2,510.75", "low": "2,470.10", "close": "2,480.00"},
        "volume": "1,23,456",
    })
    q = g.get_quote("RELIANCE")
    assert q["ltp"] == 2500.5
    assert (q["open"], q["day_high"], q["day_low"], q["prev_close"]) == (2490.0, 2510.75, 2470.1, 2480.0)
    assert q["volume"] == 123456
    assert q["simulated"] is False


def test_ksb_valid_data_with_null_volume_does_not_crash(monkeypatch):
    """KSB-style: valid price but absent volume -> parses, volume 0 (not fabricated)."""
    g = _quote_provider(monkeypatch, {
        "last_price": 712.35,
        "ohlc": {"open": 700.0, "high": 720.0, "low": 698.5, "close": 705.0},
        "volume": None,
    })
    q = g.get_quote("KSB")
    assert q["ltp"] == 712.35
    assert q["volume"] == 0  # absence of data, never invented


def test_quote_volume_as_float_string_no_valueerror(monkeypatch):
    """int('12345.0') would raise ValueError in the old code — must not now."""
    g = _quote_provider(monkeypatch, {
        "last_price": 100.0, "ohlc": {"open": 99, "high": 101, "low": 98, "close": 100},
        "volume": "12345.0",
    })
    q = g.get_quote("KSB")
    assert q["volume"] == 12345


def test_quote_null_last_price_raises_precise_providererror(monkeypatch):
    g = _quote_provider(monkeypatch, {
        "last_price": None,
        "ohlc": {"open": 700.0, "high": 720.0, "low": 698.5, "close": 705.0},
        "volume": 1000,
    })
    with pytest.raises(ProviderError) as ei:
        g.get_quote("KSB")
    msg = str(ei.value)
    assert "KSB" in msg and "last_price" in msg  # exact missing field named


def test_quote_pathological_fields_raise_providererror_not_valueerror(monkeypatch):
    g = _quote_provider(monkeypatch, {
        "last_price": "N/A",
        "ohlc": {"open": "-", "high": "", "low": None, "close": "x"},
        "volume": "abc",
    })
    # must be a classified ProviderError, never a raw ValueError
    with pytest.raises(ProviderError):
        g.get_quote("KSB")
    try:
        g.get_quote("KSB")
    except ProviderError:
        pass
    except ValueError:
        pytest.fail("raw ValueError leaked from get_quote — root cause not fixed")


def test_quote_empty_string_price_raises_providererror(monkeypatch):
    g = _quote_provider(monkeypatch, {"last_price": "", "ohlc": {}, "volume": ""})
    with pytest.raises(ProviderError):
        g.get_quote("KSB")


# -------------------- safe wrapper: no per-symbol substitution --------------

def _raise(exc):
    def _f(*a, **k):
        raise exc
    return _f


def test_safe_quote_reraises_per_symbol_when_feed_healthy(monkeypatch):
    live = GrowwV1Provider("k", "JBSWY3DPEHPK3PXP")
    monkeypatch.setattr(live, "get_quote", _raise(ProviderError("quote data unavailable for KSB: last_price missing/invalid")))
    monkeypatch.setattr(live, "health", lambda: {"mode": "LIVE", "verified": True})
    safe = prov._SafeLiveProvider(live)
    with pytest.raises(ProviderError):
        safe.get_quote("KSB")  # healthy feed -> never silently substitute sim data


def test_safe_bars_reraises_per_symbol_when_feed_healthy(monkeypatch):
    live = GrowwV1Provider("k", "JBSWY3DPEHPK3PXP")
    monkeypatch.setattr(live, "get_bars", _raise(ProviderError("data quality failure for KSB")))
    monkeypatch.setattr(live, "health", lambda: {"mode": "LIVE", "verified": True})
    safe = prov._SafeLiveProvider(live)
    with pytest.raises(ProviderError):
        safe.get_bars("KSB")


def test_safe_quote_falls_back_to_sim_when_feed_down(monkeypatch):
    live = GrowwV1Provider("k", "JBSWY3DPEHPK3PXP")
    monkeypatch.setattr(live, "get_quote", _raise(ProviderError("rate-limited")))
    monkeypatch.setattr(live, "health", lambda: {"mode": "FAILURE", "verified": False, "detail": "down"})
    safe = prov._SafeLiveProvider(live)
    q = safe.get_quote("RELIANCE")
    assert q["simulated"] is True  # whole feed down -> app-wide SIMULATED/DEMO


def test_safe_feed_down_memoized_no_reprobe(monkeypatch):
    live = GrowwV1Provider("k", "JBSWY3DPEHPK3PXP")
    monkeypatch.setattr(live, "get_quote", _raise(ProviderError("rate-limited")))
    health_calls = {"n": 0}

    def health():
        health_calls["n"] += 1
        return {"mode": "FAILURE", "verified": False, "detail": "down"}

    monkeypatch.setattr(live, "health", health)
    safe = prov._SafeLiveProvider(live)
    for _ in range(5):
        assert safe.get_quote("RELIANCE")["simulated"] is True
    assert health_calls["n"] == 1  # memoized ~30s -> feed not re-probed per symbol


# --------------------------- token reuse (no re-auth) -----------------------

def test_quote_reuses_token_no_unnecessary_reauth(monkeypatch):
    g = GrowwV1Provider("k-reuse-unique", "JBSWY3DPEHPK3PXP")
    auth_calls = {"n": 0}

    def fake_post(*a, **k):
        auth_calls["n"] += 1
        return _Resp(200, {"token": "tok", "expiry": (datetime.now(timezone.utc) + timedelta(hours=6)).isoformat()})

    def fake_get(*a, **k):
        return _Resp(200, {"status": "SUCCESS", "payload": {
            "last_price": 100, "ohlc": {"open": 99, "high": 101, "low": 98, "close": 100}, "volume": 10}})

    monkeypatch.setattr(prov.requests, "post", fake_post)
    monkeypatch.setattr(prov.requests, "get", fake_get)
    for sym in ("RELIANCE", "TCS", "INFY", "KSB"):
        assert g.get_quote(sym)["ltp"] == 100.0
    assert auth_calls["n"] == 1  # authenticated once; token reused across symbols


# ----------------------- scan guard: one bad symbol can't crash -------------

def test_run_scan_skips_unverifiable_symbol_without_crashing(monkeypatch):
    universe = [
        {"symbol": "RELIANCE", "name": "Reliance", "sector": "Energy"},
        {"symbol": "KSB", "name": "KSB Ltd", "sector": "Industrials"},
        {"symbol": "TCS", "name": "TCS", "sector": "IT"},
    ]
    monkeypatch.setattr(engine, "UNIVERSE", universe)
    monkeypatch.setattr(engine, "build_context", lambda: {
        "regime": "NEUTRAL", "sector_detail": [], "breadth": 50})
    monkeypatch.setattr(engine, "regime_payload", lambda ctx: {})

    def fake_analyze(sym, ctx, use_live=True, meta=None):
        if sym == "KSB":
            raise ProviderError("quote data unavailable for KSB: last_price missing/invalid (got None)")
        return {"symbol": sym, "name": sym, "sector": "X", "quote": {"fresh": True}}

    monkeypatch.setattr(engine, "analyze_stock", fake_analyze)
    # Quality-filter the healthy ones so run_pass/reconcile are never exercised.
    monkeypatch.setattr(engine, "prefilter", lambda a: {
        "status": "FAIL", "reasons": ["liquidity"], "data_quality": {"status": "FAIL"}})

    class _PStat:
        @staticmethod
        def status_payload():
            return {"executable_allowed": False, "provider": "groww-v1", "kind": "SIMULATED",
                    "mode": "SIMULATED", "label": "SIMULATED", "simulated": True, "verified": False,
                    "detail": "x", "session": "CLOSED", "note": "LIVE DATA REQUIRED — NO EXECUTABLE SETUP."}

    monkeypatch.setattr(prov, "status_payload", _PStat.status_payload)

    scan = engine.run_scan()  # must NOT raise
    assert scan["summary"]["universe"] == 3  # KSB counted as attempted
    assert scan["summary"]["quality_filtered"] == 3  # 2 FAIL-filtered + 1 unverified
    filtered_syms = {f["symbol"] for f in scan["filtered"]}
    assert "KSB" in filtered_syms
    ksb = next(f for f in scan["filtered"] if f["symbol"] == "KSB")
    assert "could not be verified" in " ".join(ksb["reasons"]).lower()
    assert scan["dashboard"]["status"] == "RED"  # strict safe mode preserved
