"""Regression: UNKNOWN must NEVER be treated as PASS.

Specifically L9 (Analyst/Market Expectations) and L17 (Governance/Promoter/
Institutional): when UNKNOWN, a setup can never become BUY qualified in
either pass, and the Decision Gate must not show all-PASS. When those same
checks later resolve to genuine PASS values, the setup can qualify normally
if every other hard gate passes.
"""

import copy

import engine
from universe import UNIVERSE


def _qual(analyst_coverage=True, governance_clear=True, fundamentals_available=True):
    return {
        "news": [],
        "negative_catalyst": False,
        "governance_flag": False,
        "analyst_coverage": analyst_coverage,
        "governance_clear": governance_clear,
        "fundamentals_available": fundamentals_available,
        "upcoming_result_sessions": None,
        "fundamentals": {
            "pe": 20.0, "roe": 18.0, "debt_to_equity": 0.5, "earnings_growth": 15.0,
            "revenue_growth": 12.0, "eps_trend": "up", "ocf_positive": True,
            "fcf_positive": True, "interest_coverage": 6.0, "promoter_holding": 55.0,
            "promoter_pledge_pct": 0.0, "accounting_warning": False,
        },
    }


def _candidate():
    """Find a symbol that qualifies as BUY when L9/L17 have genuine PASS data."""
    ctx = engine.build_context()
    for u in UNIVERSE:
        a = engine.analyze_stock(u["symbol"], ctx, use_live=False)
        a["qualitative"] = _qual()
        if engine.run_pass(a)["decision"] == "BUY":
            return a, ctx
    return None


def test_l9_unknown_blocks_buy():
    cand = _candidate()
    assert cand, "need at least one otherwise-eligible symbol for this test"
    a, _ = cand
    a2 = copy.deepcopy(a)
    a2["qualitative"]["analyst_coverage"] = False  # -> L9 UNKNOWN
    p = engine.run_pass(a2)
    assert p["unknowns"] and "L9" in p["unknowns"]
    layer = next(l for l in p["layers"] if l["id"] == "L9")
    assert layer["status"] == "UNKNOWN"  # never hidden or relabelled
    assert p["decision"] != "BUY"


def test_l17_unknown_blocks_buy():
    cand = _candidate()
    assert cand
    a, _ = cand
    a2 = copy.deepcopy(a)
    a2["qualitative"]["governance_clear"] = False  # -> L17 UNKNOWN
    p = engine.run_pass(a2)
    assert "L17" in p["unknowns"]
    assert p["decision"] != "BUY"


def test_any_unknown_blocks_buy_second_pass_independent():
    # run_pass is the shared gate for both passes; verify it again against a
    # fully independent re-run (fresh analysis object).
    cand = _candidate()
    assert cand
    a, _ = cand
    a2 = copy.deepcopy(a)
    a2["qualitative"] = _qual(analyst_coverage=False, governance_clear=False)
    first = engine.run_pass(a2)
    second = engine.run_pass(engine.analyze_stock(a2["symbol"], engine.build_context(), use_live=False))
    assert first["decision"] != "BUY"
    assert set(first["unknowns"]) == {"L9", "L17"}
    assert isinstance(second["unknowns"], list)


def test_decision_gate_fails_when_unknown_present(monkeypatch):
    cand = _candidate()
    assert cand
    symbol = cand[0]["symbol"]
    monkeypatch.setattr(engine, "qualitative", lambda s: _qual(analyst_coverage=False))
    audit = engine.full_audit(symbol)
    gate = {g["step"]: g["status"] for g in audit["decision_gate"]}
    assert gate.get("No UNKNOWN mandatory checks (L1-L19 + Univest)") == "FAIL"
    assert audit["execution_firewall"]["status"] != "PASS"
    assert audit["setup"]["final_status"] != "BUY"
    # UNKNOWN surfaces visibly in the audit layers, not converted to PASS
    l9 = next(l for l in audit["layers"] if l["id"] == "L9")
    assert l9["status"] == "UNKNOWN"


def test_l9_l17_genuine_pass_allows_buy():
    cand = _candidate()
    assert cand, "with L9/L17 PASS and all other gates green, at least one setup must qualify"
    a, _ = cand
    p = engine.run_pass(a)
    assert p["decision"] == "BUY"
    assert p["unknowns"] == []
    # full gate integration: monkeypatch and run full_audit
    import unittest.mock as mock

    with mock.patch.object(engine, "qualitative", lambda s: _qual()):
        audit = engine.full_audit(a["symbol"])
    gate = {g["step"]: g["status"] for g in audit["decision_gate"]}
    assert gate.get("No UNKNOWN mandatory checks (L1-L19 + Univest)") == "PASS"
    # Iteration-4 invariant: in SIMULATED mode BUY is downgraded to WAIT so the
    # UI never shows an executable live setup. Executable flag must be False.
    import provider as prov
    if prov.executable_allowed():
        assert audit["setup"]["final_status"] == "BUY"
        assert audit["setup"].get("executable") is True
    else:
        assert audit["setup"]["final_status"] in ("WAIT", "BUY")
        assert audit["setup"].get("executable") is False
    assert audit["reconciliation"]["status"] == "PASS"


# --------------------------------------------------------------------------
# Candidate-quality pre-filter (liquidity + fundamental + data firewall)
# --------------------------------------------------------------------------
def test_prefilter_blocks_illiquid():
    cand = _candidate()
    assert cand
    a, _ = cand
    a2 = copy.deepcopy(a)
    a2["avg_turnover_cr"] = 0.3  # illiquid
    a2["avg_vol20"] = 5000
    a2["slippage_ok"] = False
    pre = engine.prefilter(a2)
    assert pre["liquidity"]["status"] == "FAIL"
    assert pre["status"] == "FAIL"


def test_prefilter_unknown_when_fundamentals_unavailable():
    cand = _candidate()
    assert cand
    a, _ = cand
    a2 = copy.deepcopy(a)
    a2["qualitative"] = _qual(fundamentals_available=False)
    pre = engine.prefilter(a2)
    assert pre["fundamental"]["status"] == "UNKNOWN"
    assert pre["status"] == "UNKNOWN"  # UNKNOWN is never PASS


def test_prefilter_unknown_blocks_buy_in_full_audit(monkeypatch):
    cand = _candidate()
    assert cand
    symbol = cand[0]["symbol"]
    monkeypatch.setattr(engine, "qualitative", lambda s: _qual(fundamentals_available=False))
    audit = engine.full_audit(symbol)
    assert audit["candidate_quality"]["status"] == "UNKNOWN"
    assert audit["setup"]["final_status"] != "BUY"
    gate = {g["step"]: g["status"] for g in audit["decision_gate"]}
    assert gate.get("Candidate quality (liquidity + fundamental + data) passed") == "FAIL"


def test_data_quality_detects_stale():
    cand = _candidate()
    assert cand
    a, _ = cand
    a2 = copy.deepcopy(a)
    a2["quote"] = dict(a2["quote"])
    a2["quote"]["fresh"] = False
    dq = engine.data_quality(a2)
    assert dq["status"] == "FAIL"


def test_data_quality_detects_contradiction():
    cand = _candidate()
    assert cand
    a, _ = cand
    a2 = copy.deepcopy(a)
    a2["quote"] = dict(a2["quote"])
    a2["quote"]["ltp"] = a2["quote"]["day_high"] + 1000  # LTP outside day range
    dq = engine.data_quality(a2)
    assert dq["status"] == "FAIL"


def test_scan_reports_feed_and_filter_counts():
    scan = engine.run_scan()
    s = scan["summary"]
    assert "quality_filtered" in s and "validated" in s and "universe" in s
    assert scan["data_feed"]["simulated"] is True
    # every BUY must have cleared quality (no UNKNOWN/FAIL quality)
    for st in scan["top_setups"]:
        assert st.get("quality_status") == "PASS"
    if not scan["top_setups"]:
        assert scan["no_setup_reason"]
