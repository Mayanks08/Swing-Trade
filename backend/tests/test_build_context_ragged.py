"""Regression for the production Fresh Scan crash:

  ValueError: setting an array element with a sequence. The requested array
  has an inhomogeneous shape after 1 dimensions. The detected shape was
  (26,) + inhomogeneous part.

Root cause: engine.build_context() fed the 26 NIFTY50 close series straight
into np.array([...]). With the adaptive historical fetch, symbols legitimately
return DIFFERENT numbers of valid bars (100-220), so the list of arrays was
ragged and NumPy refused the conversion. The simulated provider always returns
a fixed bar count, which is why the SIMULATED test suite never caught it.

Fix: build_context truncates every series to a common window (rectangular
panel by construction), skips members with too little history, and raises a
precise ProviderError (naming the field) if too few members remain. The
breadth/VIX proxies skip short-history symbols instead of indexing past the
end. These tests use a ragged fake provider to lock the behavior in.
"""

import numpy as np
import pytest

import engine
import provider as prov


def _bars(n, base=100.0):
    out = []
    for i in range(n):
        px = base + i * 0.1
        out.append({"date": f"2026-{(i % 12) + 1:02d}-{(i % 28) + 1:02d}",
                    "open": px, "high": px + 2, "low": px - 2, "close": px + 1,
                    "volume": 1000 + i})
    return out


class RaggedProvider:
    """Mimics LIVE behavior: different symbols return different bar counts."""

    name = "ragged-test"

    def __init__(self, lengths=None):
        self._lengths = lengths or {}

    def get_bars(self, symbol):
        return _bars(self._lengths.get(symbol, 220))

    def get_quote(self, symbol):
        return {"symbol": symbol, "ltp": 100.0, "open": 99.0, "prev_close": 98.0,
                "day_high": 101.0, "day_low": 97.0, "volume": 1000,
                "fresh": True, "integrity_issues": []}


@pytest.fixture()
def ragged(monkeypatch):
    # 3 members with 100/140/60 bars, one with only 10 (skipped), rest 220.
    lengths = {"KSB": 100, "TCS": 140, "INFY": 60, "HDFCBANK": 10}
    monkeypatch.setattr(engine, "PROVIDER", RaggedProvider(lengths))
    return lengths


def test_build_context_handles_ragged_series(ragged):
    ctx = engine.build_context()  # must NOT raise ValueError (26,) inhomogeneous
    assert ctx["regime"] in ("Strong Risk-On", "Risk-On", "Neutral", "Cautious", "Risk-Off")
    assert isinstance(ctx["breadth"], float)
    assert 0 <= ctx["breadth"] <= 100


def test_build_context_panel_is_rectangular(ragged, monkeypatch):
    """The Nifty proxy panel must be a homogeneous 2-D array."""
    captured = []
    real_array = np.array
    def spy(obj, dtype=None):
        arr = real_array(obj, dtype=dtype)
        if getattr(arr, "ndim", 0) == 2:
            captured.append(arr.shape)
        return arr
    monkeypatch.setattr(engine.np, "array", spy)
    engine.build_context()
    assert captured, "expected a 2-D panel construction"
    shape = captured[0]
    assert shape[0] >= engine.CONTEXT_MIN_MEMBERS
    assert shape[1] == 60  # truncated to the shortest qualifying series (INFY=60)


def test_build_context_insufficient_members_raises_precise_error(monkeypatch):
    monkeypatch.setattr(engine, "PROVIDER", RaggedProvider({s: 10 for s in engine.NIFTY50}))
    with pytest.raises(prov.ProviderError, match="NIFTY50 close series"):
        engine.build_context()


def test_analyze_stock_rejects_too_short_history(monkeypatch):
    """Per-symbol guard: < MIN_ANALYSIS_BARS candles -> precise ProviderError,
    never an IndexError/ValueError from closes[-21] style indexing."""
    monkeypatch.setattr(engine, "PROVIDER", RaggedProvider({"KSB": 10}))
    ctx = engine.build_context()
    with pytest.raises(prov.ProviderError, match="insufficient price history"):
        engine.analyze_stock("KSB", ctx, meta={"symbol": "KSB", "name": "KSB Ltd", "sector": "Industrials"})


def test_breadth_skips_short_history_symbol(monkeypatch):
    # one universe symbol with only 5 bars -> previously c[-21] IndexError
    monkeypatch.setattr(engine, "PROVIDER", RaggedProvider({engine.UNIVERSE[0]["symbol"]: 5}))
    ctx = engine.build_context()  # must not raise IndexError
    assert isinstance(ctx["breadth"], float)


def test_run_scan_completes_with_mixed_bar_lengths(ragged, monkeypatch):
    """Full Fresh Scan pipeline with ragged LIVE-like bar lengths must finish.
    Uses the REAL build_context (the actual regression site) driven by the
    ragged provider."""
    # route every analysis through the quality filter so run_pass/reconcile
    # internals are not exercised here (they are covered elsewhere)
    monkeypatch.setattr(engine, "prefilter", lambda a: {
        "status": "FAIL", "reasons": ["liquidity"], "data_quality": {"status": "FAIL"}})

    class _PStat:
        @staticmethod
        def status_payload():
            return {"executable_allowed": False, "provider": "ragged", "kind": "SIMULATED",
                    "mode": "SIMULATED", "label": "SIMULATED", "simulated": True,
                    "verified": False, "detail": "x", "session": "CLOSED",
                    "note": "LIVE DATA REQUIRED — NO EXECUTABLE SETUP."}

    monkeypatch.setattr(prov, "status_payload", _PStat.status_payload)
    scan = engine.run_scan()
    assert scan["summary"]["universe"] == len(engine.UNIVERSE)
    assert scan["summary"]["final"] == 0
    assert scan["dashboard"]["status"] == "RED"
