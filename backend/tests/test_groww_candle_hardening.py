"""Groww historical-candle hardening + rate-limit handling tests (mocked HTTP).

Covers the production failure observed on the installed APK:
  "malformed candle for RELIANCE: float() argument must be a string or a
  real number, not 'NoneType'"
i.e. a partial/null OHLC row from GET /v1/historical/candles must NEVER crash
the whole request: the bad row is skipped, valid rows keep processing, and
nothing is ever fabricated. Also covers auth/data rate-limit hardening:
Retry-After respect, exponential backoff with caps, concurrent-auth collapse,
fail-fast (no retry storms), safe SIMULATED fallback, and automatic recovery.
"""

import threading
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

import provider as prov
import routes_groww as rg
from provider import GrowwV1Provider, ProviderError

GOOD_QUOTE = {
    "symbol": "RELIANCE", "ltp": 2500.0, "open": 2490.0, "prev_close": 2480.0,
    "day_high": 2510.0, "day_low": 2470.0, "volume": 123456,
    "fresh": True, "integrity_issues": [],
}


class _Resp:
    def __init__(self, status, body=None, headers=None):
        self.status_code = status
        self._body = body or {}
        self.headers = headers or {}

    def json(self):
        return self._body


def _rows(days, base=100.0, bad=()):
    """Official 7-element candles [ts,o,h,l,c,vol,oi]; indices in `bad` get null OHLC."""
    out = []
    today = datetime.now(prov.IST).date()
    for i, d in enumerate(days):
        date = (today - timedelta(days=d)).isoformat()
        if i in bad:
            out.append([f"{date}T09:15:00", None, None, None, None, None, None])
        else:
            out.append([f"{date}T09:15:00", base, base + 2, base - 2, base + 1, 100000 + i, None])
    return out


def _provider(monkeypatch, chunk_candles):
    g = GrowwV1Provider("k-candles", "JBSWY3DPEHPK3PXP")
    monkeypatch.setattr(g, "_ensure_instruments", lambda: g._inst_map.update(
        {"RELIANCE": "NSE-RELIANCE", "TCS": "NSE-TCS", "INFY": "NSE-INFY"}))
    calls = {"n": 0}

    def fake_get(path, params):
        i = calls["n"]
        calls["n"] += 1
        return {"status": "SUCCESS", "payload": {"candles": chunk_candles[i] if i < len(chunk_candles) else []}}

    monkeypatch.setattr(g, "_get", fake_get)
    return g, calls


# ---------------- historical candle parsing hardening ----------------

def test_null_ohlc_candle_skipped_not_crash(monkeypatch):
    """The APK production case: null-OHLC rows must not crash the request."""
    chunks = [
        _rows(range(250, 160, -1)),
        _rows(range(150, 60, -1), bad=(3, 7)),
        _rows(range(50, 0, -1), bad=(0,)),
    ]
    g, calls = _provider(monkeypatch, chunks)
    bars = g.get_bars("RELIANCE")
    dates = [b["date"] for b in bars]
    assert dates == sorted(dates)  # chronological order preserved
    assert len(dates) == len(set(dates))  # de-duplicated across chunks
    assert all(b["open"] > 0 and b["high"] >= b["low"] for b in bars)
    # adaptive fetch: 90 valid after chunk 0 (<100) -> chunk 1 adds 88 -> 178 >= 100 -> stop
    assert calls["n"] == 2
    assert g._last_bars_meta["skipped"] == 2
    assert g._last_bars_meta["fetched"] == 180
    assert g._last_bars_meta["valid"] == 178
    assert g._last_bars_meta["stop"] == "min_valid_reached"


def test_adaptive_fetch_extends_until_100_valid(monkeypatch):
    """Sparse chunks must trigger additional chunks until >= 100 valid candles."""
    chunks = [_rows(range(0, 30)), _rows(range(30, 60)), _rows(range(60, 90)), _rows(range(90, 120))]
    g, calls = _provider(monkeypatch, chunks)
    bars = g.get_bars("RELIANCE")
    assert calls["n"] == 4  # 30/60/90 -> still <100, 4th chunk reaches 120 -> stop
    assert len(bars) == 120
    assert g._last_bars_meta["requests"] == 4
    assert g._last_bars_meta["stop"] == "min_valid_reached"


def test_adaptive_fetch_early_stop_saves_requests(monkeypatch):
    """A healthy symbol needs just one request — no fixed 3-chunk waste."""
    chunks = [_rows(range(0, 130))]
    g, calls = _provider(monkeypatch, chunks)
    bars = g.get_bars("RELIANCE")
    assert calls["n"] == 1
    assert len(bars) == 130


def test_adaptive_fetch_budget_exhaustion_reports_reason(monkeypatch):
    """Genuinely insufficient history: hard budget cap, clear FAIL reason, no storm."""
    chunks = [_rows(range(0, 15)), _rows(range(15, 30)), _rows(range(30, 45)),
              _rows(range(45, 60)), _rows(range(60, 75)), _rows(range(75, 90))]
    g, calls = _provider(monkeypatch, chunks)
    bars = g.get_bars("TCS")
    assert calls["n"] == prov.MAX_HISTORY_CHUNKS == 6  # hard cap — never more
    assert len(bars) == 90  # < 100 -> the verification gate keeps FAIL
    assert g._last_bars_meta["stop"] == "max_budget"
    assert g._last_bars_meta["requests"] == 6


def test_adaptive_fetch_stops_when_history_exhausted(monkeypatch):
    """Two consecutive empty chunks mean Groww has no older data — stop probing."""
    chunks = [_rows(range(0, 40)), [], []]
    g, calls = _provider(monkeypatch, chunks)
    bars = g.get_bars("INFY")
    assert calls["n"] == 3  # 1 data chunk + 2 empty probes, then stop
    assert g._last_bars_meta["stop"] == "no_more_history"
    assert len(bars) == 40


def test_malformed_rows_skipped_valid_kept(monkeypatch):
    today = datetime.now(prov.IST).date()
    rows = [
        [f"{(today - timedelta(days=5)).isoformat()}T09:15:00", 10.0, 11.0, 9.5, 10.5, 500, None],  # valid
        [f"{(today - timedelta(days=4)).isoformat()}T09:15:00", None, 11.0, 9.5, 10.5, 500, None],  # null open: kept, open None
        [f"{(today - timedelta(days=3)).isoformat()}T09:15:00", 10.0, 11.0],                        # truncated row
        ["not-a-date", 10.0, 11.0, 9.5, 10.5, 500, None],                                           # bad timestamp
        [f"{(today - timedelta(days=2)).isoformat()}T09:15:00", float("nan"), 11.0, 9.5, 10.5, 500, None],  # NaN
        {"timestamp": f"{(today - timedelta(days=1)).isoformat()}T09:15:00",
         "open": "12.5", "high": 13.0, "low": 12.0, "close": 12.75, "volume": None},                # dict shape
    ]
    g, _ = _provider(monkeypatch, [rows, [], []])
    bars = g.get_bars("TCS")
    assert len(bars) == 4  # two full rows + the null-open and NaN-open rows (open kept as None)
    assert [b["date"] for b in bars] == sorted(b["date"] for b in bars)
    assert bars[0]["open"] == 10.0 and bars[0]["volume"] == 500
    assert bars[1]["open"] is None and bars[1]["close"] == 10.5  # open never guessed
    assert bars[2]["open"] is None  # NaN open treated as missing, not substituted
    assert bars[3]["open"] == 12.5 and bars[3]["volume"] == 0  # numeric strings OK; null volume -> 0


def test_groww_daily_candles_without_open_are_usable(monkeypatch):
    """Groww's /v1/historical/candles returns null open on every daily row (seen live
    2026-10-09): bars must still build and pattern detection must not crash."""
    import engine

    today = datetime.now(prov.IST).date()
    rows = [[f"{(today - timedelta(days=d)).isoformat()}T00:00:00", None, 106.0 + d % 3, 98.0, 100.0 + d % 5, 1000 + d, None]
            for d in range(130, 0, -1)]
    g, _ = _provider(monkeypatch, [rows, [], []])
    bars = g.get_bars("RELIANCE")
    assert len(bars) == 130 and all(b["open"] is None for b in bars)
    names = [p["name"] for p in engine.candle_patterns(bars)]
    assert not any("engulfing" in n or "wick" in n for n in names)  # open-based patterns skipped


def test_all_null_candles_is_data_quality_failure(monkeypatch):
    today = datetime.now(prov.IST).date()
    rows = [[f"{(today - timedelta(days=d)).isoformat()}T09:15:00", None, None, None, None, 0, None]
            for d in range(10, 0, -1)]
    g, _ = _provider(monkeypatch, [rows, [], []])
    with pytest.raises(ProviderError, match="data quality"):
        g.get_bars("INFY")


def test_no_fabrication_of_missing_values(monkeypatch):
    today = datetime.now(prov.IST).date()
    d_null = (today - timedelta(days=3)).isoformat()
    rows = [
        [f"{d_null}T09:15:00", None, None, None, None, None, None],
        [f"{(today - timedelta(days=2)).isoformat()}T09:15:00", 50.0, 51.0, 49.0, 50.5, 900, None],
    ]
    g, _ = _provider(monkeypatch, [rows, [], []])
    bars = g.get_bars("RELIANCE")
    assert len(bars) == 1
    assert all(b["date"] != d_null for b in bars)  # skipped, never substituted/interpolated


def test_float_none_can_never_occur(monkeypatch):
    """Every malformed variant returns None from the validator — no raise."""
    bad_variants = [
        None, "x", 42, [], [1, 2], {"open": None},
        ["2026-01-01T00:00:00", 1, None, 1, 1, 1, None],
        ["2026-01-01T00:00:00", 1, 1, None, 1, 1, None],
        ["2026-01-01T00:00:00", 1, 1, 1, None, 1, None],
        ["2026-13-40T00:00:00", 1, 1, 1, 1, 1, None],  # impossible calendar date
        [None, 1, 1, 1, 1, 1, None],
        ["2026-01-01T00:00:00", 1, True, 1, 1, 1, None],  # bool is not a price
        ["2026-01-01T00:00:00", 1, float("inf"), 1, 1, 1, None],
    ]
    for c in bad_variants:
        assert GrowwV1Provider._parse_candle(c) is None
    # An unusable open alone (null / bool / non-finite) keeps the candle with open None.
    for o in (None, True, float("inf")):
        kept = GrowwV1Provider._parse_candle(["2026-01-01T00:00:00", o, 1, 1, 1, 1, None])
        assert kept is not None and kept["open"] is None and kept["close"] == 1.0
    good = GrowwV1Provider._parse_candle(["2026-01-05T09:15:00", 100, 102.5, "99.5", 101, 123456, None])
    assert good == {"date": "2026-01-05", "open": 100.0, "high": 102.5, "low": 99.5, "close": 101.0, "volume": 123456}


# ---------------- rate-limit hardening ----------------

def test_retry_after_parsing():
    assert prov._retry_after_seconds(SimpleNamespace(headers={"Retry-After": "120"})) == 120
    assert prov._retry_after_seconds(SimpleNamespace(headers={})) == 0
    assert prov._retry_after_seconds(SimpleNamespace(headers={"Retry-After": "garbage"})) == 0


def test_token_429_respects_retry_after(monkeypatch):
    g = GrowwV1Provider("k-429-ra", "JBSWY3DPEHPK3PXP")
    posts = {"n": 0}

    def fake_post(*a, **k):
        posts["n"] += 1
        return _Resp(429, headers={"Retry-After": "300"})

    monkeypatch.setattr(prov.requests, "post", fake_post)
    with pytest.raises(ProviderError, match="rate-limited"):
        g._new_token()
    assert posts["n"] == 1
    assert g._token_cooldown_until > time.time() + 250  # ~300s from Retry-After
    # While cooling down, NO further HTTP request is made
    with pytest.raises(ProviderError, match="rate-limited"):
        g._new_token()
    assert posts["n"] == 1


def test_token_429_exponential_backoff_without_retry_after(monkeypatch):
    g = GrowwV1Provider("k-429-exp", "JBSWY3DPEHPK3PXP")
    monkeypatch.setattr(prov.requests, "post", lambda *a, **k: _Resp(429))
    for expected in (120, 240, 480):
        with pytest.raises(ProviderError, match="rate-limited"):
            g._new_token()
        wait = g._token_cooldown_until - time.time()
        assert expected - 5 < wait <= expected
        g._token_cooldown_until = 0  # simulate cooldown elapsed -> safe auto-retry
        k = g._cache_key()
        prov._AUTH_COOLDOWN[k] = (0.0, prov._AUTH_COOLDOWN[k][1])


def test_concurrent_token_requests_collapse_to_one(monkeypatch):
    g = GrowwV1Provider("k-concurrent", "JBSWY3DPEHPK3PXP")
    posts = {"n": 0}
    barrier = threading.Barrier(6)

    def fake_post(*a, **k):
        posts["n"] += 1
        time.sleep(0.05)
        return _Resp(200, {"token": "tok", "expiry": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()})

    monkeypatch.setattr(prov.requests, "post", fake_post)

    def worker():
        barrier.wait()
        assert g._token_value() == "tok"

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    barrier.wait()
    for t in threads:
        t.join()
    assert posts["n"] == 1  # duplicate concurrent auth requests collapsed


def test_data_429_fails_fast_without_retry_storm(monkeypatch):
    g = GrowwV1Provider("k-data429", "JBSWY3DPEHPK3PXP")
    g._token, g._expiry = "tok", None
    gets = {"n": 0}

    def fake_get(*a, **k):
        gets["n"] += 1
        return _Resp(429, headers={"Retry-After": "120"})

    monkeypatch.setattr(prov.requests, "get", fake_get)
    with pytest.raises(ProviderError, match="rate limit"):
        g._get("/v1/live-data/ltp", {"segment": "CASH", "exchange_symbols": "NSE_RELIANCE"})
    assert gets["n"] == 1  # fail fast — no in-loop retry hammering
    with pytest.raises(ProviderError, match="rate-limited"):
        g._get("/v1/live-data/ltp", {"segment": "CASH"})
    assert gets["n"] == 1  # cooldown: zero further HTTP calls


def test_data_rate_limit_recovery_after_cooldown(monkeypatch):
    g = GrowwV1Provider("k-recover", "JBSWY3DPEHPK3PXP")
    g._token, g._expiry = "tok", None
    g._data_cooldown_until = time.time() - 1  # already expired
    g._data_rl_strikes = 2
    ok = {"status": "SUCCESS", "payload": {"NSE_RELIANCE": 2500.0}}
    monkeypatch.setattr(prov.requests, "get", lambda *a, **k: _Resp(200, ok))
    body = g._get("/v1/live-data/ltp", {})
    assert body == ok
    assert g._data_rl_strikes == 0  # backoff strikes reset on success


def test_200_with_failure_rate_limit_body_also_backs_off(monkeypatch):
    g = GrowwV1Provider("k-body429", "JBSWY3DPEHPK3PXP")
    g._token, g._expiry = "tok", None
    body = {"status": "FAILURE", "error": {"code": "429", "message": "Rate limit has breached for your request."}}
    monkeypatch.setattr(prov.requests, "get", lambda *a, **k: _Resp(200, body))
    with pytest.raises(ProviderError, match="rate limit"):
        g._get("/v1/live-data/ltp", {})
    assert g._data_cooldown_until > time.time()  # backed off, not retried in-loop


# ---------------- safe fallback + verification gate ----------------

def test_rate_limited_feed_falls_back_to_simulated(monkeypatch):
    g = GrowwV1Provider("k-fallback", "JBSWY3DPEHPK3PXP")
    monkeypatch.setattr(g, "_get", lambda *a, **k: (_ for _ in ()).throw(ProviderError("data rate-limited — backing off")))
    safe = prov._SafeLiveProvider(g)
    bars = safe.get_bars("RELIANCE")  # never raises — deterministic SIMULATED fallback
    assert bars and all(set(b) == {"date", "open", "high", "low", "close", "volume"} for b in bars)
    h = safe.health()
    assert h["mode"] == "SIMULATED"  # never a fake/stale LIVE
    assert "SIMULATED" in h["detail"]


def test_verify_never_live_verified_on_auth_429(monkeypatch):
    def boom(self):
        raise ProviderError("auth rate-limited (429) — backing off 120s")

    monkeypatch.setattr(GrowwV1Provider, "_new_token", boom)
    status, checks, err = rg.verify_credentials("k", "JBSWY3DPEHPK3PXP")
    assert status == "ERROR" and checks["authentication"] is False
    assert status != "LIVE_VERIFIED"


def test_verify_gate_requires_sufficient_valid_candles(monkeypatch):
    monkeypatch.setattr(GrowwV1Provider, "_new_token", lambda self: "tok")
    monkeypatch.setattr(GrowwV1Provider, "_get", lambda self, path, params: {"status": "SUCCESS", "payload": {}})
    monkeypatch.setattr(GrowwV1Provider, "get_quote", lambda self, s: dict(GOOD_QUOTE))

    def short_bars(self, s):
        self._inst_map = {"RELIANCE": "NSE-RELIANCE"}
        self._last_bars_meta = {"fetched": 60, "valid": 40, "skipped": 20, "requests": 6, "stop": "max_budget"}
        return [{"date": f"2026-01-{(i % 28) + 1:02d}", "open": 1, "high": 2, "low": 1, "close": 1.5, "volume": 10} for i in range(40)]

    monkeypatch.setattr(GrowwV1Provider, "get_bars", short_bars)
    status, checks, err = rg.verify_credentials("k", "JBSWY3DPEHPK3PXP")
    assert status == "ERROR"
    assert checks["historical_candles"] is False  # 40 < 100 valid -> data quality failure
    assert "quality" in (err or "").lower()
    assert "max_budget" in (err or "")  # exact reason reported, threshold NOT lowered
    assert status != "LIVE_VERIFIED"


def test_auth_cooldown_shared_across_instances(monkeypatch):
    posts = {"n": 0}

    def fake_post(*a, **k):
        posts["n"] += 1
        return _Resp(429)

    monkeypatch.setattr(prov.requests, "post", fake_post)
    with pytest.raises(ProviderError, match="rate-limited"):
        GrowwV1Provider("k-shared-cd", "JBSWY3DPEHPK3PXP")._new_token()
    assert posts["n"] == 1
    # A brand-new instance (what each Connect / Re-Verify creates) must respect it
    with pytest.raises(ProviderError, match="rate-limited"):
        GrowwV1Provider("k-shared-cd", "JBSWY3DPEHPK3PXP")._new_token()
    assert posts["n"] == 1
    assert prov.auth_cooldown_until("k-shared-cd") > time.time() + 100


def test_verify_makes_no_auth_call_while_in_cooldown(monkeypatch):
    posts = {"n": 0}

    def fake_post(*a, **k):
        posts["n"] += 1
        return _Resp(429)

    monkeypatch.setattr(prov.requests, "post", fake_post)
    status, checks, err = rg.verify_credentials("k-verify-cd", "JBSWY3DPEHPK3PXP")
    assert status == "ERROR" and posts["n"] == 1
    status, checks, err = rg.verify_credentials("k-verify-cd", "JBSWY3DPEHPK3PXP")
    assert status == "ERROR" and checks["authentication"] is False
    assert posts["n"] == 1  # second Re-Verify did not hit Groww
    assert rg._retry_after_iso("k-verify-cd") is not None
