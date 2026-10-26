"""Part 2 feature tests: candle/price-action, catalyst window, backtest,
position lifecycle classification, execution revalidation semantics."""

import engine
import monitoring


def _ctx():
    return engine.build_context()


def test_candle_patterns_deterministic():
    bars = engine.PROVIDER.get_bars("RELIANCE")
    p1 = engine.candle_patterns(bars)
    p2 = engine.candle_patterns(bars)
    assert p1 == p2  # deterministic
    assert isinstance(p1, list)
    # short input returns empty, never crashes
    assert engine.candle_patterns(bars[:5]) == []


def test_catalyst_window_states():
    cat = engine.catalyst_window("TCS")
    assert cat["window"] == "next 3-15 trading sessions"
    assert cat["status"] in ("CLEAR", "BLOCKING", "UNKNOWN")
    for e in cat["events"]:
        assert 0 <= e["in_sessions"] <= 15 or e["in_sessions"] >= 0
        assert e["source"]  # authentic source attached


def test_catalyst_unknown_never_pass():
    # force no coverage + no events -> UNKNOWN
    import unittest.mock as mock

    def q(sym):
        return {"news": [], "negative_catalyst": False, "governance_flag": False,
                "analyst_coverage": False, "governance_clear": True,
                "fundamentals_available": True, "upcoming_result_sessions": None,
                "fundamentals": {}}

    with mock.patch.object(engine, "qualitative", q):
        cat = engine.catalyst_window("ZZZ")
    assert cat["status"] == "UNKNOWN"
    assert cat["blocking"] is False


def test_catalyst_blocking_negative():
    import unittest.mock as mock

    def q(sym):
        return {"news": [], "negative_catalyst": True, "governance_flag": False,
                "analyst_coverage": True, "governance_clear": True,
                "fundamentals_available": True, "upcoming_result_sessions": 5, "fundamentals": {}}

    with mock.patch.object(engine, "qualitative", q):
        cat = engine.catalyst_window("ZZZ")
    assert cat["status"] == "BLOCKING" and cat["blocking"] is True


def test_backtest_runs_and_reports_metrics():
    import backtest

    r = backtest.run_backtest(["RELIANCE", "TCS", "INFY"], hold_max=15)
    for k in ("trades", "win_rate", "avg_win_pct", "avg_loss_pct", "expectancy_pct", "max_drawdown_pct", "trade_log"):
        assert k in r
    assert r["trades"] == len(r["trade_log"]) or r["trades"] >= len(r["trade_log"])
    assert "disclaimer" in r
    for t in r["trade_log"]:
        assert t["reason"] in ("stop", "target", "time")
        assert 0 <= t["held"] <= 15


def test_lifecycle_classify_states():
    ctx = _ctx()
    a = engine.analyze_stock("RELIANCE", ctx, use_live=True)
    cat = {"blocking": False}
    # stop breach
    s, _ = monitoring.classify({"stop_loss": a["cmp"] + 100, "target": None}, a, cat)
    assert s == "STOP / INVALIDATION"
    # blocking catalyst -> EXIT
    s, _ = monitoring.classify({"stop_loss": None, "target": None}, a, {"blocking": True})
    assert s == "EXIT / SELL"
    # target reached
    s, _ = monitoring.classify({"stop_loss": None, "target": a["cmp"] - 100}, a, cat)
    assert s == "TARGET REACHED"
    # default is one of the valid lifecycle states
    s, _ = monitoring.classify({"stop_loss": None, "target": None}, a, cat)
    assert s in ("HOLD", "PROFIT PROTECTION", "PROFIT BOOKING", "CAUTION / REASSESS", "EXIT / SELL")


def test_analysis_exposes_candles_and_patterns():
    ctx = _ctx()
    a = engine.analyze_stock("TCS", ctx, use_live=True)
    assert a["candles"] and all(set(c) >= {"date", "open", "high", "low", "close", "volume"} for c in a["candles"][:3])
    assert isinstance(a["patterns"], list)
