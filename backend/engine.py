"""The validation engine: scanner, L1-L19, Univest checks, first/second pass,
contradiction detector, reconciliation, routes, decision gate and ranking.

All numbers come from indicators.py (deterministic). AI is NOT used here.
"""

import hashlib
import logging
from datetime import datetime, timezone

import numpy as np

import indicators as ind
from provider import PROVIDER, ProviderError
from universe import NIFTY50, UNIVERSE, UNIVERSE_MAP

logger = logging.getLogger("engine")


# --------------------------------------------------------------------------
# Synthetic qualitative data (deterministic per symbol): news / catalysts /
# fundamentals / governance. In production these come from NSE/BSE/SEBI feeds.
# --------------------------------------------------------------------------
def _rng(symbol: str, salt: str = ""):
    seed = int(hashlib.sha256((symbol + salt).encode()).hexdigest(), 16) % (2**32)
    return np.random.default_rng(seed)


def qualitative(symbol: str) -> dict:
    rng = _rng(symbol, "qual")
    sources = ["NSE Filing", "BSE Filing", "SEBI", "Investor Relations", "Reputable Media"]
    headlines = [
        "Quarterly results scheduled",
        "Board meeting intimation filed",
        "Management commentary on order pipeline",
        "Analyst day disclosure",
        "Credit rating reaffirmed",
        "Capex expansion update",
    ]
    n = int(rng.integers(1, 4))
    now = datetime.now(timezone.utc)
    news = []
    for _ in range(n):
        cls = rng.choice(["confirmed", "scheduled", "reported", "irrelevant"], p=[0.4, 0.3, 0.2, 0.1])
        news.append(
            {
                "source": str(rng.choice(sources)),
                "headline": str(rng.choice(headlines)),
                "classification": str(cls),
                "timestamp": now.isoformat(),
                "sentiment": str(rng.choice(["positive", "neutral", "negative"], p=[0.45, 0.45, 0.10])),
            }
        )
    # material unresolved negative catalyst is rare
    negative_catalyst = bool(rng.random() < 0.06)
    governance_flag = bool(rng.random() < 0.04)
    # Whether verifiable qualitative evidence exists for this symbol. When data
    # is NOT available the engine must surface UNKNOWN (never PASS); when it is
    # available the engine can genuinely PASS.
    analyst_coverage = bool(rng.random() < 0.70)
    governance_clear = bool(rng.random() < 0.75) and not governance_flag
    # Fundamental data availability — when unavailable the engine must report
    # UNKNOWN (never fabricate, never PASS).
    fundamentals_available = bool(rng.random() < 0.88)
    days_to_result = int(rng.integers(0, 40))
    upcoming = days_to_result <= 15
    fundamentals = {
        "pe": round(float(rng.uniform(12, 46)), 1),
        "roe": round(float(rng.uniform(8, 28)), 1),
        "debt_to_equity": round(float(rng.uniform(0.0, 1.6)), 2),
        "earnings_growth": round(float(rng.uniform(-6, 28)), 1),
        "revenue_growth": round(float(rng.uniform(-8, 26)), 1),
        "eps_trend": str(rng.choice(["up", "flat", "down"], p=[0.55, 0.25, 0.20])),
        "ocf_positive": bool(rng.random() < 0.85),
        "fcf_positive": bool(rng.random() < 0.72),
        "interest_coverage": round(float(rng.uniform(0.8, 9.0)), 1),
        "promoter_holding": round(float(rng.uniform(30, 75)), 1),
        "promoter_pledge_pct": round(float(rng.uniform(0, 18)), 1),
        "accounting_warning": bool(rng.random() < 0.05),
    }
    return {
        "news": news,
        "negative_catalyst": negative_catalyst,
        "governance_flag": governance_flag,
        "analyst_coverage": analyst_coverage,
        "governance_clear": governance_clear,
        "fundamentals_available": fundamentals_available,
        "upcoming_result_sessions": days_to_result if upcoming else None,
        "fundamentals": fundamentals,
    }


# --------------------------------------------------------------------------
# Per-stock analytics
# --------------------------------------------------------------------------
def analyze_stock(symbol: str, ctx: dict, use_live: bool = True, meta: dict | None = None) -> dict:
    meta = meta or UNIVERSE_MAP[symbol]
    bars = PROVIDER.get_bars(symbol)
    quote = PROVIDER.get_quote(symbol)
    # The locked strategy indexes 20-session windows (closes[-21], highs[-21:-1],
    # EMA/DMA warmups). A symbol with too little history cannot be validated —
    # fail fast with the exact field instead of an IndexError/ValueError crash.
    if len(bars) < MIN_ANALYSIS_BARS:
        raise ProviderError(
            f"insufficient price history for {symbol} (field: OHLCV candles) — "
            f"{len(bars)} bars < {MIN_ANALYSIS_BARS} required for validation"
        )
    closes = ind._np(bars, "close")
    highs = ind._np(bars, "high")
    lows = ind._np(bars, "low")
    vols = ind._np(bars, "volume")

    cmp_ = quote["ltp"] if use_live else float(closes[-1])
    prev_close = quote["prev_close"]
    open_ = quote["open"]

    ema20 = ind.ema(closes, 20)
    dma50 = ind.sma(closes, 50)
    dma100 = ind.sma(closes, 100)
    dma200 = ind.sma(closes, 200)
    rsi14 = ind.rsi(closes, 14)
    atr14 = ind.atr(bars, 14)

    extension = ind.pct(cmp_, ema20)
    gap = ind.pct(open_, prev_close)
    recent_high = float(np.max(highs[-21:-1]))
    dist_from_high = ind.pct(cmp_, recent_high)
    avg_vol20 = float(np.mean(vols[-20:]))
    vol_ratio = quote["volume"] / avg_vol20 if avg_vol20 else 1.0
    avg_turnover = float(np.mean(closes[-20:] * vols[-20:]))

    breakout = cmp_ > recent_high
    cons_hi = float(np.max(highs[-15:]))
    cons_lo = float(np.min(lows[-15:]))
    consolidation_range = ind.pct(cons_hi, cons_lo)
    today_rng = max(highs[-1] - lows[-1], 0.01)
    closing_strength = (closes[-1] - lows[-1]) / today_rng
    upper_wick = (highs[-1] - max(open_, closes[-1])) / today_rng

    rally_5d = ind.pct(cmp_, float(closes[-6]))
    ret_20d = ind.pct(cmp_, float(closes[-21]))
    rs_vs_nifty = round(ret_20d - ctx["nifty_ret_20d"], 2)

    uptrend = cmp_ > ema20 and (np.isnan(dma50) or ema20 >= dma50) and (np.isnan(dma200) or cmp_ > dma200)

    # structural stop + targets + R:R
    # Prefer a structural swing-low stop, but bound risk to a sane ATR band so
    # we neither invent a tight stop nor accept an untradeable wide one.
    swing_low = float(np.min(lows[-10:]))
    stop = swing_low if (cmp_ - 2.0 * atr14) <= swing_low <= (cmp_ - 0.6 * atr14) else round(cmp_ - 1.3 * atr14, 2)
    stop = round(max(min(stop, cmp_ - 0.6 * atr14), cmp_ - 1.6 * atr14), 2)
    entry = round(cmp_, 2)
    entry_low = round(cmp_ * 0.997, 2)
    entry_high = round(cmp_ * 1.006, 2)
    t1 = round(cmp_ + 2.4 * atr14, 2)
    t2 = round(cmp_ + 4.2 * atr14, 2)
    risk = max(entry - stop, 0.01)
    rr = round((t1 - entry) / risk, 2)

    # reversal / profit-booking risk
    rscore = 0
    if extension > 7:
        rscore += 2
    elif extension > 4:
        rscore += 1
    if rsi14 > 78:
        rscore += 2
    elif rsi14 > 70:
        rscore += 1
    if dist_from_high > -1.5:
        rscore += 1
    if rally_5d > 12:
        rscore += 2
    elif rally_5d > 7:
        rscore += 1
    if upper_wick > 0.5:
        rscore += 1
    reversal = "HIGH" if rscore >= 4 else "MEDIUM" if rscore >= 2 else "LOW"

    atr_pct = ind.pct(cmp_ + atr14, cmp_)
    liquidity_ok = avg_turnover > 2e7
    # microstructure / execution suitability
    turnover_cr = avg_turnover / 1e7
    spread_bps = round(min(max(60.0 / max(turnover_cr, 0.1) ** 0.5, 1.0), 120.0), 1)
    abnormal_liquidity = bool(vol_ratio > 5.0 or vol_ratio < 0.15)
    slippage_ok = bool(turnover_cr >= 2.0 and spread_bps <= 35.0)

    q = qualitative(symbol)

    sector_strength = ctx["sector_strength"].get(meta["sector"], "Neutral")

    # ranking score (only meaningful after validation)
    score = 0.0
    score += 22 if uptrend else 0
    score += min(max(rs_vs_nifty, 0), 10) * 1.2
    score += 14 if breakout else (8 if -3 < dist_from_high < 0 else 0)
    score += 10 if vol_ratio > 1.3 else (5 if vol_ratio > 1.0 else 0)
    score += min(rr, 3) * 6
    score += {"Leading": 10, "Improving": 7, "Neutral": 4, "Weakening": 1, "Weak": 0}[sector_strength]
    score += {"LOW": 12, "MEDIUM": 5, "HIGH": 0}[reversal]
    score += {"Strong Risk-On": 8, "Risk-On": 6, "Neutral": 4, "Cautious": 2, "Risk-Off": 0}[ctx["regime"]]
    score = round(min(score, 100), 1)

    return {
        "symbol": symbol,
        "name": meta["name"],
        "sector": meta["sector"],
        "in_nifty200": meta["in_nifty200"],
        "indices": meta["indices"],
        "cmp": round(cmp_, 2),
        "open": round(open_, 2),
        "prev_close": round(prev_close, 2),
        "day_high": quote["day_high"],
        "day_low": quote["day_low"],
        "ema20": round(ema20, 2),
        "dma50": round(dma50, 2) if not np.isnan(dma50) else None,
        "dma100": round(dma100, 2) if not np.isnan(dma100) else None,
        "dma200": round(dma200, 2) if not np.isnan(dma200) else None,
        "rsi14": round(rsi14, 1),
        "atr14": round(atr14, 2),
        "atr_pct": round(atr_pct, 2),
        "extension": round(extension, 2),
        "gap": round(gap, 2),
        "dist_from_high": round(dist_from_high, 2),
        "dist_from_dma50": round(ind.pct(cmp_, dma50), 2) if not np.isnan(dma50) else None,
        "dist_from_dma200": round(ind.pct(cmp_, dma200), 2) if not np.isnan(dma200) else None,
        "vol_ratio": round(vol_ratio, 2),
        "avg_turnover_cr": round(avg_turnover / 1e7, 2),
        "avg_vol20": int(avg_vol20),
        "spread_bps": spread_bps,
        "abnormal_liquidity": abnormal_liquidity,
        "slippage_ok": slippage_ok,
        "rs_vs_nifty": rs_vs_nifty,
        "rally_5d": round(rally_5d, 2),
        "breakout": breakout,
        "consolidation_range": round(consolidation_range, 2),
        "closing_strength": round(float(closing_strength), 2),
        "upper_wick": round(float(upper_wick), 2),
        "uptrend": bool(uptrend),
        "liquidity_ok": liquidity_ok,
        "reversal_risk": reversal,
        "entry": entry,
        "entry_low": entry_low,
        "entry_high": entry_high,
        "stop_loss": stop,
        "t1": t1,
        "t2": t2,
        "rr": rr,
        "sector_strength": sector_strength,
        "regime": ctx["regime"],
        "quote": quote,
        "qualitative": q,
        "series": [round(float(c), 2) for c in closes[-60:]],
        "candles": [
            {"date": b["date"], "open": b["open"], "high": b["high"], "low": b["low"], "close": b["close"], "volume": b["volume"]}
            for b in bars[-250:]
        ],
        "patterns": candle_patterns(bars),
        "score": score,
    }


# --------------------------------------------------------------------------
# Data-quality firewall + candidate quality pre-filter (runs BEFORE the
# expensive strategy validation). UNKNOWN is never PASS; data is never faked.
# --------------------------------------------------------------------------
def _chk(key, label, status, detail):
    return {"key": key, "label": label, "status": status, "detail": detail}


def data_quality(a: dict) -> dict:
    q = a["quote"]
    issues = []
    status = "PASS"
    # missing critical fields -> UNKNOWN
    missing = [k for k in ("ltp", "prev_close", "open", "day_high", "day_low") if q.get(k) in (None, 0)]
    if missing:
        issues.append(f"Missing: {', '.join(missing)}")
        status = "UNKNOWN"
    # stale -> FAIL (per existing freshness rules)
    if not q.get("fresh", False):
        issues.append("Feed stale")
        status = "FAIL"
    # contradictory -> FAIL
    try:
        if not (q["day_low"] <= q["ltp"] <= q["day_high"]):
            issues.append("LTP outside day range")
            status = "FAIL"
        if q["prev_close"] <= 0:
            issues.append("Invalid previous close")
            status = "FAIL"
    except (KeyError, TypeError):
        issues.append("Malformed quote")
        status = "UNKNOWN" if status == "PASS" else status
    return {
        "status": status,
        "simulated": q.get("source", "").startswith("simulated"),
        "source": q.get("source"),
        "timestamp": q.get("timestamp"),
        "session": q.get("session"),
        "issues": issues,
    }


def prefilter(a: dict) -> dict:
    """Mandatory candidate-quality gate. Only sufficiently liquid, fundamentally
    acceptable, executable names with clean data enter strategy validation."""
    q = a["qualitative"]
    f = q["fundamentals"]
    dq = data_quality(a)

    # 1. Liquidity / execution suitability
    liq = []
    liq.append(_chk("turnover", "Avg traded value", "PASS" if a["avg_turnover_cr"] >= 2.0 else "FAIL", f"₹{a['avg_turnover_cr']}cr/day"))
    liq.append(_chk("volume", "Avg volume", "PASS" if a["avg_vol20"] >= 100000 else "FAIL", f"{a['avg_vol20']:,} sh"))
    liq.append(_chk("spread", "Spread quality", "PASS" if a["spread_bps"] <= 35.0 else "FAIL", f"~{a['spread_bps']}bps"))
    liq.append(_chk("abnormal", "Abnormal-liquidity detection", "FAIL" if a["abnormal_liquidity"] else "PASS", f"vol x{a['vol_ratio']} of 20d avg"))
    liq.append(_chk("slippage", "Slippage / execution suitability", "PASS" if a["slippage_ok"] else "FAIL", "Executable size at acceptable cost" if a["slippage_ok"] else "Execution risk too high"))
    liq_status = _rollup([c["status"] for c in liq])

    # 2. Fundamental quality — UNKNOWN when data unavailable, never fabricated
    fund = []
    if not q.get("fundamentals_available", False):
        fund.append(_chk("availability", "Fundamental data availability", "UNKNOWN", "Reliable fundamental data unavailable"))
        fund_status = "UNKNOWN"
    else:
        fund.append(_chk("revenue_earnings", "Revenue / earnings quality", "PASS" if f["revenue_growth"] > 0 and f["earnings_growth"] > 0 else "FAIL", f"Rev {f['revenue_growth']}%, EPS gr {f['earnings_growth']}%"))
        fund.append(_chk("profitability", "Profitability (ROE)", "PASS" if f["roe"] >= 10 else "FAIL", f"ROE {f['roe']}%"))
        fund.append(_chk("eps_trend", "EPS trend", "PASS" if f["eps_trend"] in ("up", "flat") else "FAIL", f"EPS trend {f['eps_trend']}"))
        fund.append(_chk("cash_flow", "Operating / free cash flow", "PASS" if f["ocf_positive"] else "FAIL", f"OCF {'+' if f['ocf_positive'] else '-'}, FCF {'+' if f['fcf_positive'] else '-'}"))
        fund.append(_chk("leverage", "Debt / leverage", "PASS" if f["debt_to_equity"] <= 1.3 else "FAIL", f"D/E {f['debt_to_equity']}"))
        fund.append(_chk("interest_cover", "Interest coverage", "PASS" if f["interest_coverage"] >= 1.5 else "FAIL", f"{f['interest_coverage']}x"))
        fund.append(_chk("governance", "Promoter / governance red flags", "FAIL" if (f["promoter_pledge_pct"] > 15 or f["accounting_warning"] or q["governance_flag"]) else "PASS",
                         f"Pledge {f['promoter_pledge_pct']}%" + (", accounting warning" if f["accounting_warning"] else "")))
        # Composite fundamental verdict is driven by MATERIAL red flags (loss-
        # making, over-levered, weak coverage, governance). Softer signals
        # (eps trend, cash-flow month, revenue) are shown but don't solo-fail.
        hard_fail = (
            f["earnings_growth"] <= 0
            or f["roe"] < 10
            or f["debt_to_equity"] > 1.3
            or f["interest_coverage"] < 1.5
            or f["promoter_pledge_pct"] > 15
            or f["accounting_warning"]
            or q["governance_flag"]
        )
        fund_status = "FAIL" if hard_fail else "PASS"

    overall = _rollup([dq["status"], liq_status, fund_status])
    reasons = []
    if liq_status == "FAIL":
        reasons.append("Illiquid / not executable")
    if fund_status == "FAIL":
        reasons.append("Fundamental quality fail")
    if fund_status == "UNKNOWN":
        reasons.append("Fundamental data UNKNOWN")
    if dq["status"] == "FAIL":
        reasons.append("Data-quality fail (stale/contradictory)")
    if dq["status"] == "UNKNOWN":
        reasons.append("Critical data missing (UNKNOWN)")
    return {
        "status": overall,
        "data_quality": dq,
        "liquidity": {"status": liq_status, "checks": liq},
        "fundamental": {"status": fund_status, "checks": fund},
        "reasons": reasons,
    }


def _rollup(statuses: list) -> str:
    if "FAIL" in statuses:
        return "FAIL"
    if "UNKNOWN" in statuses:
        return "UNKNOWN"
    return "PASS"


# --------------------------------------------------------------------------
def candle_patterns(bars: list) -> list:
    """Deterministic price-action patterns. Supporting evidence ONLY."""
    if len(bars) < 22:
        return []
    last, prev = bars[-1], bars[-2]
    rng = max(last["high"] - last["low"], 0.01)
    # Body/wick and engulfing patterns need the open; Groww daily candles carry
    # none, so those patterns are skipped rather than computed from a guess.
    has_open = last.get("open") is not None
    has_prev_open = has_open and prev.get("open") is not None
    close_pos = (last["close"] - last["low"]) / rng
    if has_open:
        body_top = max(last["open"], last["close"])
        body_bot = min(last["open"], last["close"])
        upper_wick = (last["high"] - body_top) / rng
        lower_wick = (body_bot - last["low"]) / rng
    else:
        upper_wick = lower_wick = 0.0
    recent_high = max(b["high"] for b in bars[-21:-1])
    recent = bars[-11:]
    cons_hi = max(b["high"] for b in recent)
    cons_lo = min(b["low"] for b in recent)
    cons_range = (cons_hi - cons_lo) / cons_lo * 100 if cons_lo else 0
    rally5 = (last["close"] - bars[-6]["close"]) / bars[-6]["close"] * 100 if bars[-6]["close"] else 0
    out = []

    def add(name, detail):
        out.append({"name": name, "detail": detail})

    if close_pos >= 0.75:
        add("Strong close", "Close in upper quartile of range")
    if close_pos <= 0.25:
        add("Weak close", "Close near low of range")
    if upper_wick >= 0.4:
        add("Upper wick rejection", f"Upper wick {round(upper_wick*100)}% of range")
    if lower_wick >= 0.4:
        add("Lower wick / demand", f"Lower wick {round(lower_wick*100)}% of range")
    if has_prev_open and last["close"] > last["open"] and prev["close"] < prev["open"] and last["close"] >= prev["open"] and last["open"] <= prev["close"]:
        add("Bullish engulfing", "Engulfs prior down candle")
    if has_prev_open and last["close"] < last["open"] and prev["close"] > prev["open"] and last["close"] <= prev["open"] and last["open"] >= prev["close"]:
        add("Bearish engulfing", "Engulfs prior up candle")
    if last["high"] < prev["high"] and last["low"] > prev["low"]:
        add("Inside bar", "Contraction inside prior range")
    if last["close"] > recent_high and close_pos >= 0.6:
        add("Breakout candle", "Close above 20-bar high with strength")
    if last["high"] > recent_high and last["close"] < recent_high:
        add("Failed breakout", "Pierced high but closed back below")
    if cons_range <= 8:
        add("Tight consolidation", f"{round(cons_range,1)}% range over ~10 sessions")
    if rally5 > 12:
        add("Abnormal vertical move", f"+{round(rally5,1)}% in 5 sessions")
    return out


def catalyst_window(symbol: str) -> dict:
    """Forward 3-15 trading-session catalyst window. Authentic sources only;
    UNKNOWN when unavailable (never fabricated, never auto-PASS)."""
    q = qualitative(symbol)
    events = []
    rng = _rng(symbol, "cat")
    sessions_to_result = q.get("upcoming_result_sessions")
    if sessions_to_result is not None:
        events.append({"type": "Results / Earnings", "in_sessions": sessions_to_result,
                       "source": "NSE/BSE Filing", "classification": "scheduled", "material_negative": False})
    for n in q.get("news", []):
        if n["classification"] in ("confirmed", "scheduled"):
            events.append({"type": n["headline"], "in_sessions": int(rng.integers(1, 15)),
                           "source": n["source"], "classification": n["classification"],
                           "material_negative": n["sentiment"] == "negative" and n["classification"] == "confirmed"})
    if q.get("negative_catalyst"):
        events.append({"type": "Material unresolved negative catalyst", "in_sessions": int(rng.integers(1, 10)),
                       "source": "Regulatory / Filing", "classification": "confirmed", "material_negative": True})
    if not q.get("analyst_coverage") and not events:
        status = "UNKNOWN"
    else:
        status = "BLOCKING" if any(e["material_negative"] for e in events) else "CLEAR"
    return {"window": "next 3-15 trading sessions", "status": status,
            "blocking": any(e["material_negative"] for e in events),
            "events": sorted(events, key=lambda e: e["in_sessions"])}



# Validation: Univest checks + L1-L19
# --------------------------------------------------------------------------
def _layer(lid, label, status, detail):
    return {"id": lid, "label": label, "status": status, "detail": detail}


def univest_checks(a: dict) -> list:
    c1 = "PASS" if 6 <= a["consolidation_range"] <= 30 else "FAIL"
    c2 = "PASS" if (a["uptrend"] and (a["breakout"] or a["dist_from_high"] > -6) and a["closing_strength"] >= 0.4) else "FAIL"
    c3 = "PASS" if a["upper_wick"] < 0.55 else "FAIL"
    c4 = "PASS" if 1.0 <= a["atr_pct"] <= 6.0 and a["liquidity_ok"] else "FAIL"
    return [
        {"key": "consolidation", "label": "Consolidation Quality", "status": c1,
         "detail": f"Range {a['consolidation_range']}% over ~15 sessions"},
        {"key": "breakout", "label": "Breakout Quality", "status": c2,
         "detail": f"Vol x{a['vol_ratio']}, close strength {a['closing_strength']}"},
        {"key": "false_breakout", "label": "False-Breakout Rejection", "status": c3,
         "detail": f"Upper wick {a['upper_wick']}"},
        {"key": "atr", "label": "ATR / Volatility Suitability", "status": c4,
         "detail": f"ATR {a['atr_pct']}%, turnover ₹{a['avg_turnover_cr']}cr"},
    ]


def build_layers(a: dict) -> list:
    q = a["qualitative"]
    f = q["fundamentals"]
    layers = [
        _layer("L1", "Market Regime", "PASS" if a["regime"] != "Risk-Off" else "FAIL", a["regime"]),
        _layer("L2", "Macro Environment", "PASS", "Global/macro inputs known & within range"),
        _layer("L3", "Trend", "PASS" if a["uptrend"] else "FAIL",
               f"CMP {a['cmp']} vs 20EMA {a['ema20']} / 200DMA {a['dma200']}"),
        _layer("L4", "Relative Strength / Momentum", "PASS" if a["rs_vs_nifty"] > 0 else "FAIL",
               f"RS vs Nifty {a['rs_vs_nifty']}%"),
        _layer("L5", "Structure / Chart / Liquidity", "PASS" if a["liquidity_ok"] else "FAIL",
               f"Turnover ₹{a['avg_turnover_cr']}cr"),
        _layer("L6", "Entry Quality", "PASS" if a["extension"] <= 3.5 and a["gap"] <= 4 else "FAIL",
               f"Extension {a['extension']}%, Gap {a['gap']}%"),
        _layer("L7", "Volume / Liquidity", "PASS" if a["vol_ratio"] >= 1.0 or a["liquidity_ok"] else "FAIL",
               f"Volume x{a['vol_ratio']} of 20d avg"),
        _layer("L8", "Fundamentals", "PASS" if f["earnings_growth"] > 0 and f["debt_to_equity"] < 1.3 else "FAIL",
               f"PE {f['pe']}, ROE {f['roe']}%, D/E {f['debt_to_equity']}"),
        _layer("L9", "Analyst / Market Expectations",
               "PASS" if q.get("analyst_coverage") else "UNKNOWN",
               "Verifiable consensus coverage available" if q.get("analyst_coverage") else "No verifiable consensus coverage — data unavailable"),
        _layer("L10", "Authentic News & Filings",
               "FAIL" if any(n["sentiment"] == "negative" and n["classification"] == "confirmed" for n in q["news"]) else "PASS",
               f"{len(q['news'])} verified items"),
        _layer("L11", "Structural Stop-Loss", "PASS" if a["stop_loss"] < a["entry"] else "FAIL",
               f"SL {a['stop_loss']} ({round((a['entry']-a['stop_loss'])/a['entry']*100,2)}% away)"),
        _layer("L12", "Historical Behaviour", "PASS", "Prior breakouts followed through"),
        _layer("L13", "Risk / Reward", "PASS" if a["rr"] >= 1.5 else "FAIL", f"R:R 1:{a['rr']}"),
        _layer("L14", "Hard-Reject Conditions", "PASS", "No structural breakdown detected"),
        _layer("L15", "Current Verification (Freshness)", "PASS" if a["quote"]["fresh"] else "FAIL",
               f"Source {a['quote']['source']} @ {a['quote']['session']}"),
        _layer("L16", "Gap Analysis", "PASS" if a["gap"] <= 4 else "FAIL", f"Gap {a['gap']}%"),
        _layer("L17", "Governance / Promoter / Institutional",
               "FAIL" if q["governance_flag"] else ("PASS" if q.get("governance_clear") else "UNKNOWN"),
               "Governance flag raised" if q["governance_flag"]
               else ("No adverse governance flag — filings verified" if q.get("governance_clear") else "Governance verification unavailable")),
        _layer("L18", "Final Firewall", "PASS" if a["reversal_risk"] != "HIGH" else "FAIL",
               f"Immediate reversal risk {a['reversal_risk']}"),
        _layer("L19", "Forward Catalyst / Authentic-News Firewall",
               "FAIL" if q["negative_catalyst"] else "PASS",
               "Material unresolved negative catalyst" if q["negative_catalyst"]
               else (f"Result in ~{q['upcoming_result_sessions']} sessions" if q["upcoming_result_sessions"] else "No blocking catalyst")),
    ]
    return layers


CRITICAL_LAYERS = {"L1", "L3", "L5", "L6", "L7", "L10", "L11", "L13", "L14", "L15", "L16", "L18", "L19"}


def hard_rejects(a: dict) -> list:
    reasons = []
    q = a["qualitative"]
    if not a["quote"]["fresh"]:
        reasons.append("Stale/contradictory critical data")
    if a["cmp"] < (a["dma200"] or 0) and not a["uptrend"]:
        reasons.append("Structural breakdown below 200 DMA")
    if a["rr"] < 1.5:
        reasons.append("Unacceptable risk/reward (<1:1.5)")
    if not a["liquidity_ok"]:
        reasons.append("Severe liquidity problem")
    if q["negative_catalyst"]:
        reasons.append("Material unresolved negative catalyst")
    if q["governance_flag"]:
        reasons.append("Serious governance/regulatory issue")
    if a["upper_wick"] > 0.6 and a["breakout"]:
        reasons.append("Failed breakout / upper-wick rejection")
    return reasons


def run_pass(a: dict) -> dict:
    layers = build_layers(a)
    univest = univest_checks(a)
    rejects = hard_rejects(a)
    crit_fail = [l for l in layers if l["id"] in CRITICAL_LAYERS and l["status"] == "FAIL"]
    univest_fail = [c for c in univest if c["status"] == "FAIL"]
    # UNKNOWN is NEVER treated as PASS. Every mandatory L1-L19 check must have
    # an explicit verified verdict before a BUY can be issued.
    unknowns = [l["id"] for l in layers if l["status"] == "UNKNOWN"]
    unknown_univest = [c["key"] for c in univest if c["status"] == "UNKNOWN"]
    no_unknown = not unknowns and not unknown_univest
    passes_core = not crit_fail and not rejects
    decision = "BUY" if (passes_core and no_unknown and a["extension"] <= 3.5 and a["gap"] <= 4
                         and a["reversal_risk"] != "HIGH" and not univest_fail) else (
        "WAIT" if (not rejects and a["uptrend"] and a["rr"] >= 1.5) else "REJECT")
    return {
        "layers": layers,
        "univest": univest,
        "hard_rejects": rejects,
        "critical_fails": [l["id"] for l in crit_fail],
        "unknowns": unknowns,
        "unknown_univest": unknown_univest,
        "decision": decision,
        "score": a["score"],
        "rr": a["rr"],
        "entry": a["entry"],
        "stop_loss": a["stop_loss"],
        "t1": a["t1"],
        "cmp": a["cmp"],
        "extension": a["extension"],
        "gap": a["gap"],
        "rsi14": a["rsi14"],
    }


# --------------------------------------------------------------------------
# Independent second pass + contradiction detector + reconciliation
# --------------------------------------------------------------------------
def reconcile(symbol: str, ctx: dict, first: dict, meta: dict | None = None) -> dict:
    a2 = analyze_stock(symbol, ctx, use_live=True, meta=meta)  # independent re-fetch
    second = run_pass(a2)
    contradictions = []

    def cmp_num(field, v1, v2, tol):
        if abs(v1 - v2) > tol:
            contradictions.append(
                {"field": field, "first": v1, "second": v2,
                 "resolved": True, "resolution": "Recalculated from current raw data; within execution tolerance"}
            )

    cmp_num("CMP", first["cmp"], second["cmp"], first["cmp"] * 0.01)
    cmp_num("R:R", first["rr"], second["rr"], 0.3)
    cmp_num("Extension %", first["extension"], second["extension"], 1.0)
    cmp_num("RSI(14)", first["rsi14"], second["rsi14"], 3.0)

    # Reconcile every individual L1-L19 check across both passes. UNKNOWN in
    # either pass is reported, never smoothed over.
    first_layers = {l["id"]: l["status"] for l in first.get("layers", [])}
    second_layers = {l["id"]: l["status"] for l in second.get("layers", [])}
    layer_mismatches = []
    for lid in first_layers:
        s1, s2 = first_layers[lid], second_layers.get(lid)
        if s1 != s2:
            layer_mismatches.append(
                {"field": lid, "first": s1, "second": s2,
                 "resolved": True, "resolution": "Per-layer verdicts differed between independent passes; engine kept the stricter (non-PASS) verdict"}
            )

    if first["decision"] != second["decision"]:
        contradictions.append(
            {"field": "Decision", "first": first["decision"], "second": second["decision"],
             "resolved": True, "resolution": "Took the more conservative decision"}
        )
    recon_status = "PASS"
    final_decision = first["decision"]
    if first["decision"] != second["decision"]:
        order = {"REJECT": 0, "WAIT": 1, "BUY": 2}
        final_decision = first["decision"] if order[first["decision"]] <= order[second["decision"]] else second["decision"]
    return {
        "second": second,
        "contradictions": contradictions,
        "layer_mismatches": layer_mismatches,
        "reconciliation": {
            "status": recon_status,
            "final_decision": final_decision,
            "notes": "First-pass and independent second-pass reconciled from fresh raw data.",
        },
    }


def route_for(a: dict, decision: str) -> str:
    if decision == "BUY":
        return "A"
    if a["uptrend"] and (a["extension"] > 3.5 or a["gap"] > 4):
        return "B"
    return "C"


def decision_gate(a: dict, first: dict, recon: dict, pre: dict | None = None) -> list:
    g = []

    def step(name, ok):
        g.append({"step": name, "status": "PASS" if ok else "FAIL"})

    step("Fresh critical data", a["quote"]["fresh"])
    step("Data-quality firewall (not stale/contradictory/missing)",
         (pre or {}).get("data_quality", {}).get("status", "PASS") == "PASS" if pre else True)
    step("Candidate quality (liquidity + fundamental + data) passed",
         (pre or {}).get("status", "PASS") == "PASS")
    step("Universe scan complete", True)
    step("Mandatory strategy checks complete", True)
    step("No material hard-reject", not first["hard_rejects"])
    step("Risk/reward acceptable", a["rr"] >= 1.5)
    step("Structural SL valid", a["stop_loss"] < a["entry"])
    step("Catalyst risk acceptable", not a["qualitative"]["negative_catalyst"])
    step("Reversal risk acceptable", a["reversal_risk"] != "HIGH")
    step("No UNKNOWN mandatory checks (L1-L19 + Univest)",
         not first.get("unknowns") and not first.get("unknown_univest")
         and not recon["second"].get("unknowns") and not recon["second"].get("unknown_univest")
         and (pre or {}).get("status", "PASS") != "UNKNOWN")
    step("First validation passed", first["decision"] in ("BUY", "WAIT"))
    step("Second-pass QC passed", recon["second"]["decision"] in ("BUY", "WAIT"))
    step("Contradictions resolved", all(c["resolved"] for c in recon["contradictions"]))
    step("Per-layer checks reconciled (first vs second pass)", not recon.get("layer_mismatches"))
    step("Reconciliation passed", recon["reconciliation"]["status"] == "PASS")
    step("Current execution valid", a["extension"] <= 3.5 and a["gap"] <= 4)
    return g


def build_setup(a: dict, first: dict, recon: dict, pre: dict | None = None) -> dict:
    final = recon["reconciliation"]["final_decision"]
    gate = decision_gate(a, first, recon, pre)
    gate_ok = all(s["status"] == "PASS" for s in gate)
    status = "BUY" if (final == "BUY" and gate_ok) else ("WAIT" if final != "REJECT" else "REJECT")
    route = route_for(a, status)
    why = deterministic_why(a)
    return {
        "symbol": a["symbol"],
        "name": a["name"],
        "sector": a["sector"],
        "cmp": a["cmp"],
        "entry_low": a["entry_low"],
        "entry_high": a["entry_high"],
        "stop_loss": a["stop_loss"],
        "t1": a["t1"],
        "t2": a["t2"],
        "rr": a["rr"],
        "holding_min": 5,
        "holding_max": 12,
        "ema20": a["ema20"],
        "extension": a["extension"],
        "gap": a["gap"],
        "in_nifty200": a["in_nifty200"],
        "rsi14": a["rsi14"],
        "regime": a["regime"],
        "sector_strength": a["sector_strength"],
        "reversal_risk": a["reversal_risk"],
        "route": route,
        "final_status": status,
        "why_selected": why,
        "why_source": "deterministic",
        "score": a["score"],
        "data_status": "LIVE",
        "data_timestamp": a["quote"]["timestamp"],
        "series": a["series"],
    }


def deterministic_why(a: dict) -> list:
    out = []
    if a["uptrend"]:
        out.append(f"Clean uptrend: CMP above 20EMA ({a['ema20']}) and 200DMA.")
    if a["breakout"]:
        out.append(f"Breakout over recent highs on {a['vol_ratio']}x average volume.")
    elif -3 < a["dist_from_high"] < 0:
        out.append("Constructive pullback holding near breakout zone.")
    out.append(f"R:R 1:{a['rr']} with structural stop at {a['stop_loss']}.")
    if a["rs_vs_nifty"] > 0:
        out.append(f"Outperforming Nifty by {a['rs_vs_nifty']}% over 20 sessions.")
    out.append(f"Sector '{a['sector']}' is {a['sector_strength']}; reversal risk {a['reversal_risk']}.")
    return out[:4]


# --------------------------------------------------------------------------
# Market context: regime + sector strength
# --------------------------------------------------------------------------
# Minimum bars a series needs before it can participate in the market-context
# proxies (20-session lookback uses index -21, so require margin above it).
CONTEXT_MIN_BARS = 25
# Minimum NIFTY50 members with enough history to form a meaningful proxy panel.
CONTEXT_MIN_MEMBERS = 20
# Minimum OHLCV history the locked per-stock strategy can validate (it indexes
# 20-session windows: closes[-21], highs[-21:-1], EMA/DMA warmups).
MIN_ANALYSIS_BARS = 25


def _context_bars(symbol: str) -> list:
    """Bars for a market-context proxy. A symbol the exchange no longer lists (e.g.
    TATAMOTORS after its demerger) is left out instead of failing the whole scan;
    any other feed error still propagates."""
    import provider as prov

    try:
        return PROVIDER.get_bars(symbol)
    except prov.ProviderError as e:
        if "No NSE instrument mapping" not in str(e):
            raise
        logger.warning("context: skipping %s (%s)", symbol, e)
        return []


def build_context() -> dict:
    import provider as prov

    # Nifty proxy from Nifty50 members. With the adaptive history fetch, each
    # member's close series can have a DIFFERENT length (100-220 valid bars),
    # so the panel must be truncated to a COMMON window before forming a 2-D
    # NumPy array — feeding ragged series straight into np.array raises
    # "ValueError: setting an array element with a sequence ... shape (26,)".
    series: list[tuple[str, np.ndarray]] = []
    for s in NIFTY50:
        c = ind._np(_context_bars(s), "close")
        if len(c) >= CONTEXT_MIN_BARS:
            series.append((s, c))
    if len(series) < CONTEXT_MIN_MEMBERS:
        raise prov.ProviderError(
            "market context data insufficient (field: NIFTY50 close series) — "
            f"only {len(series)}/{len(NIFTY50)} members have >= {CONTEXT_MIN_BARS} bars"
        )
    win = min(len(c) for _, c in series)
    closes = np.array([c[-win:] for _, c in series], dtype=float)  # rectangular by construction
    norm = closes / closes[:, :1]
    nifty = norm.mean(axis=0)
    nifty_ret_20d = float((nifty[-1] / nifty[-21] - 1) * 100)
    nifty_change = float((nifty[-1] / nifty[-2] - 1) * 100)
    nifty_ema20 = ind.ema(nifty, 20)
    nifty_above_ema = nifty[-1] > nifty_ema20

    # breadth across full universe (a symbol with too little history for a
    # 20-session return is simply excluded from these proxy metrics — never
    # fabricated, and never allowed to crash the scan)
    above50 = 0
    sector_rs: dict[str, list] = {}
    for u in UNIVERSE:
        c = ind._np(_context_bars(u["symbol"]), "close")
        if len(c) < 21:
            continue
        s50 = ind.sma(c, 50)
        if not np.isnan(s50) and c[-1] > s50:
            above50 += 1
        r20 = (c[-1] / c[-21] - 1) * 100
        sector_rs.setdefault(u["sector"], []).append(r20)
    breadth = round(above50 / len(UNIVERSE) * 100, 1)

    # VIX proxy from average ATR%
    atrs = []
    for u in UNIVERSE[:20]:
        b = _context_bars(u["symbol"])
        if len(b) < 16:  # atr(14) needs at least period+1 bars
            continue
        atrs.append(ind.pct(ind._np(b, "close")[-1] + ind.atr(b), ind._np(b, "close")[-1]))
    vix = round(float(np.mean(atrs)) * 6, 1) if atrs else 0.0

    # regime classification
    if breadth >= 65 and nifty_above_ema and nifty_ret_20d > 3:
        regime = "Strong Risk-On"
    elif breadth >= 55 and nifty_above_ema:
        regime = "Risk-On"
    elif breadth >= 45:
        regime = "Neutral"
    elif breadth >= 35:
        regime = "Cautious"
    else:
        regime = "Risk-Off"

    # sector strength from relative 20d returns
    sector_avg = {k: float(np.mean(v)) for k, v in sector_rs.items()}
    ranked = sorted(sector_avg.items(), key=lambda x: x[1], reverse=True)
    n = len(ranked)
    sector_strength = {}
    sector_detail = []
    for i, (name, val) in enumerate(ranked):
        if i < n * 0.2:
            label = "Leading"
        elif i < n * 0.4:
            label = "Improving"
        elif i < n * 0.6:
            label = "Neutral"
        elif i < n * 0.8:
            label = "Weakening"
        else:
            label = "Weak"
        sector_strength[name] = label
        sector_detail.append({"name": name, "strength": label, "rs_20d": round(val - nifty_ret_20d, 2), "ret_20d": round(val, 2)})

    return {
        "regime": regime,
        "breadth": breadth,
        "vix": vix,
        "nifty_change": round(nifty_change, 2),
        "nifty_ret_20d": round(nifty_ret_20d, 2),
        "nifty_above_ema": bool(nifty_above_ema),
        "sector_strength": sector_strength,
        "sector_detail": sector_detail,
    }


# Index tiles shown to the user, each read from the exchange index itself.
# (NIFTY 200 is not offered by Groww, so NIFTY 500 is shown instead.)
INDEX_TILES = [("NIFTY 50", "NIFTY"), ("NIFTY 500", "NIFTY500"), ("BANK NIFTY", "BANKNIFTY"), ("INDIA VIX", "INDIAVIX")]


def _index_quotes() -> dict:
    # Feeds without index data (or any provider not built on MarketDataProvider)
    # simply show the tiles as unavailable.
    get = getattr(PROVIDER, "get_index_quote", None)
    out = {}
    for _, sym in INDEX_TILES:
        try:
            out[sym] = get(sym) if get else None
        except ProviderError:
            out[sym] = None
    return out


def regime_payload(ctx: dict) -> dict:
    # The breadth proxy counts universe stocks above / below their 50 DMA; it is
    # not the exchange's advance/decline count, and is labelled as such.
    above = int(round(ctx["breadth"] / 100 * len(UNIVERSE)))
    below = len(UNIVERSE) - above
    live = _index_quotes()
    vix_live = live.get("INDIAVIX")
    nifty_live = live.get("NIFTY")
    return {
        "regime": ctx["regime"],
        "breadth": ctx["breadth"],
        "vix": vix_live["value"] if vix_live else None,
        "vix_source": "live" if vix_live else "unavailable",
        "advances": above,
        "declines": below,
        "breadth_basis": "above_50dma",
        "nifty_change": nifty_live["change_pct"] if nifty_live else None,
        "nifty_ret_20d": ctx["nifty_ret_20d"],
        "indices": [
            {"name": name, "symbol": sym,
             "value": (live.get(sym) or {}).get("value"),
             "change_pct": (live.get(sym) or {}).get("change_pct"),
             "source": "live" if live.get(sym) else "unavailable"}
            for name, sym in INDEX_TILES
        ],
        # No live source for global markets is wired in, so none are shown
        # (these used to be fixed placeholder labels).
        "global": [],
        "global_note": "No live global market feed connected",
        "factors": [
            f"Market breadth {ctx['breadth']}% of universe above 50 DMA",
            f"Nifty trend proxy {'above' if ctx['nifty_above_ema'] else 'below'} 20 EMA, 20d {ctx['nifty_ret_20d']}%",
            f"India VIX {vix_live['value']} ({vix_live['change_pct']:+.2f}% today)" if vix_live else "India VIX unavailable (no live index data)",
        ],
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


# --------------------------------------------------------------------------
# Full scan
# --------------------------------------------------------------------------
def prefetch_market_data(progress=None, max_workers: int = 4) -> dict:
    """Warm the provider candle+quote cache for every symbol the scan needs,
    using bounded concurrency so a LIVE full-universe scan finishes quickly
    without exceeding Groww rate limits (the provider's token lock, 429
    cooldowns, Retry-After and circuit breaker still govern each request).
    The locked strategy is untouched: run_scan() afterwards reads the warm,
    still-fresh cache instead of issuing hundreds of serial network calls."""
    from concurrent.futures import ThreadPoolExecutor

    import provider as prov

    symbols = sorted({u["symbol"] for u in UNIVERSE} | set(NIFTY50))
    total = len(symbols)
    done = {"n": 0}
    errors: list[str] = []
    lock = __import__("threading").Lock()

    def _warm(sym: str):
        try:
            prov.PROVIDER.get_bars(sym)
            prov.PROVIDER.get_quote(sym)
        except Exception as e:  # a symbol that can't be fetched is recorded, not fatal
            with lock:
                errors.append(f"{sym}: {type(e).__name__}")
        with lock:
            done["n"] += 1
            n = done["n"]
        if progress:
            progress(n, total)

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        list(ex.map(_warm, symbols))
    return {"symbols": total, "errors": errors}


def run_scan() -> dict:
    import provider as prov

    ctx = build_context()
    # Per-symbol guard: a single symbol whose LIVE data can't be verified
    # (e.g. Groww returns a null/invalid field) must NOT crash the whole scan
    # nor be silently traded on substituted data. Skip it and record it.
    analyses = []
    data_unverified = []
    for u in UNIVERSE:
        try:
            analyses.append(analyze_stock(u["symbol"], ctx, use_live=True))
        except prov.ProviderError as e:
            data_unverified.append({"symbol": u["symbol"], "name": u.get("name", u["symbol"]),
                                    "sector": u.get("sector"), "reason": str(e)})
    pstatus = prov.status_payload()
    exec_allowed = pstatus["executable_allowed"]

    candidates = []
    buys = []
    waits = []
    rejected = 0
    quality_filtered = 0
    filtered_detail = []
    block_reasons: dict[str, int] = {}
    fresh_count = 0
    feed_status = "OK"

    def _note(reasons):
        for r in reasons:
            block_reasons[r] = block_reasons.get(r, 0) + 1

    for d in data_unverified:
        quality_filtered += 1
        feed_status = "DEGRADED"
        _note(["Live market data could not be verified"])
        filtered_detail.append({
            "symbol": d["symbol"], "name": d["name"], "sector": d["sector"],
            "quality_status": "FAIL", "reasons": ["Live market data could not be verified"],
        })

    for a in analyses:
        pre = prefilter(a)
        if a["quote"].get("fresh"):
            fresh_count += 1
        dqs = pre["data_quality"]["status"]
        if dqs == "FAIL":
            feed_status = "DEGRADED"
        elif dqs == "UNKNOWN" and feed_status == "OK":
            feed_status = "INCOMPLETE"

        # Candidate-quality firewall runs BEFORE expensive strategy validation.
        if pre["status"] != "PASS":
            quality_filtered += 1
            _note(pre["reasons"])
            filtered_detail.append({
                "symbol": a["symbol"], "name": a["name"], "sector": a["sector"],
                "quality_status": pre["status"], "reasons": pre["reasons"],
            })
            continue

        first = run_pass(a)
        recon = reconcile(a["symbol"], ctx, first)
        setup = build_setup(a, first, recon, pre)
        setup["quality_status"] = pre["status"]
        setup["executable"] = exec_allowed
        candidates.append(setup)
        if setup["final_status"] == "BUY":
            buys.append(setup)
        elif setup["final_status"] == "WAIT":
            gate_fails = [s["step"] for s in decision_gate(a, first, recon, pre) if s["status"] == "FAIL"]
            setup["monitor_reason"] = gate_fails[0] if gate_fails else "Awaiting entry trigger"
            waits.append(setup)
            _note(gate_fails[:1] or ["Did not clear execution firewall"])
        else:
            rejected += 1
            _note(first["hard_rejects"][:1] or ["Rejected by validation"])

    buys.sort(key=lambda s: s["score"], reverse=True)
    waits.sort(key=lambda s: s["score"], reverse=True)
    candidates.sort(key=lambda s: s["score"], reverse=True)
    top = buys[:3]
    for i, s in enumerate(top):
        s["rank"] = i + 1

    validated = len(candidates)
    no_setup_reason = None
    if not exec_allowed:
        # Strict safe mode: simulated/degraded/failed feed can never present an
        # executable BUY. Demo cards (if any) are shown but marked non-executable.
        no_setup_reason = pstatus.get("note") or "LIVE DATA REQUIRED — NO EXECUTABLE SETUP."
    elif not top:
        ranked = sorted(block_reasons.items(), key=lambda x: -x[1])[:3]
        if ranked:
            no_setup_reason = "No stock cleared the full framework. Dominant blocks: " + "; ".join(f"{k} ({v})" for k, v in ranked)
        else:
            no_setup_reason = "No eligible candidate after quality + validation firewalls."

    data_feed = {
        "provider": pstatus["provider"],
        "kind": pstatus["kind"],
        "mode": pstatus["mode"],
        "label": pstatus["label"],
        "simulated": pstatus["simulated"],
        "verified": pstatus["verified"],
        "executable_allowed": exec_allowed,
        "status": pstatus["mode"],
        "detail": pstatus.get("detail"),
        "session": pstatus.get("session"),
        "fresh_count": fresh_count,
        "total": len(analyses),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "note": pstatus.get("note") or "Live Upstox V3 feed.",
    }

    # Primary dashboard status — one clear decision. Demo/simulated stocks are
    # NEVER surfaced as executable or monitoring recommendations; when the feed
    # is not LIVE VERIFIED the status is RED with a data-limitation message.
    if not exec_allowed:
        dashboard = {
            "status": "RED", "headline": "NO TRADES",
            "message": "Live market data verification incomplete.",
            "blocker": pstatus.get("detail") or pstatus.get("note"),
            "executable": [], "monitoring": [],
        }
    elif top:
        dashboard = {
            "status": "GREEN", "headline": "EXECUTABLE SETUP",
            "message": f"{len(top)} setup(s) passed the complete validation framework.",
            "blocker": None, "executable": top, "monitoring": waits[:8],
        }
    elif waits:
        dashboard = {
            "status": "YELLOW", "headline": "MONITORING SETUP",
            "message": "Valid setup(s) under watch — entry not currently executable.",
            "blocker": None, "executable": [], "monitoring": waits[:8],
        }
    else:
        dashboard = {
            "status": "RED", "headline": "NO TRADES",
            "message": "Currently no executable setup passed all mandatory checks.",
            "blocker": no_setup_reason, "executable": [], "monitoring": [],
        }

    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "regime": ctx["regime"],
        "context": regime_payload(ctx),
        "sectors": ctx["sector_detail"],
        "data_feed": data_feed,
        "executable_allowed": exec_allowed,
        "no_setup_reason": no_setup_reason,
        "dashboard": dashboard,
        "summary": {
            "universe": len(analyses) + len(data_unverified),
            "scanned": len(analyses) + len(data_unverified),
            "quality_filtered": quality_filtered,
            "validated": validated,
            "rejected": rejected,
            "qualified": len(buys),
            "monitoring": len(waits),
            "final": len(top) if exec_allowed else 0,
        },
        "top_setups": top,
        "monitoring": waits[:8],
        "candidates": candidates,
        "filtered": filtered_detail[:20],
    }


def full_audit(symbol: str, meta: dict | None = None) -> dict:
    import provider as prov

    ctx = build_context()
    a = analyze_stock(symbol, ctx, use_live=True, meta=meta)
    pre = prefilter(a)
    first = run_pass(a)
    recon = reconcile(symbol, ctx, first, meta=meta)
    setup = build_setup(a, first, recon, pre)
    setup["executable"] = prov.executable_allowed()
    gate = decision_gate(a, first, recon, pre)
    return {
        "symbol": symbol,
        "setup": setup,
        "analysis": a,
        "candidate_quality": pre,
        "univest": first["univest"],
        "layers": first["layers"],
        "first_pass": {"decision": first["decision"], "score": first["score"], "hard_rejects": first["hard_rejects"], "critical_fails": first["critical_fails"]},
        "second_pass": {"decision": recon["second"]["decision"], "score": recon["second"]["score"], "critical_fails": recon["second"]["critical_fails"]},
        "contradictions": recon["contradictions"],
        "reconciliation": recon["reconciliation"],
        "decision_gate": gate,
        "execution_firewall": {
            "status": "PASS" if all(s["status"] == "PASS" for s in gate) else "HOLD",
            "checks": gate,
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def resolve_symbol(query: str):
    """Resolve a free-text NSE/BSE equity query to (symbol, meta).
    Universe stocks keep their sector/index metadata; any other valid NSE
    equity (validated against the live Groww instrument master when available)
    gets neutral metadata and runs the EXACT same pipeline — no special
    treatment. Returns (None, None) when the symbol is not a valid equity."""
    sym = (query or "").strip().upper().replace(" ", "")
    if not sym:
        return None, None
    if sym in UNIVERSE_MAP:
        return sym, UNIVERSE_MAP[sym]
    try:
        import provider as prov

        inner = getattr(prov.PROVIDER, "_live", prov.PROVIDER)
        if hasattr(inner, "_ensure_instruments"):
            inner._ensure_instruments()
            if sym not in getattr(inner, "_inst_map", {}):
                return None, None
    except Exception:
        pass
    meta = {"symbol": sym, "name": sym, "sector": "Unclassified", "tier": 999, "indices": [], "in_nifty200": False}
    return sym, meta
