"""Deterministic numerical engine. No AI, no randomness here.

Every critical number (EMA/DMA/RSI/ATR/extension/gap/RR/position size/P&L)
is computed from raw OHLCV with plain code, per spec section 39.
"""

import numpy as np


def _np(bars, key):
    return np.array([b[key] for b in bars], dtype=float)


def ema(values: np.ndarray, period: int) -> float:
    if len(values) < period:
        return float("nan")
    k = 2 / (period + 1)
    e = values[0]
    for v in values[1:]:
        e = v * k + e * (1 - k)
    return float(e)


def ema_series(values: np.ndarray, period: int) -> np.ndarray:
    k = 2 / (period + 1)
    out = np.empty_like(values)
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = values[i] * k + out[i - 1] * (1 - k)
    return out


def sma(values: np.ndarray, period: int) -> float:
    if len(values) < period:
        return float("nan")
    return float(np.mean(values[-period:]))


def rsi(values: np.ndarray, period: int = 14) -> float:
    if len(values) < period + 1:
        return float("nan")
    deltas = np.diff(values)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = np.mean(gains[:period])
    avg_loss = np.mean(losses[:period])
    for i in range(period, len(deltas)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return float(100 - (100 / (1 + rs)))


def atr(bars, period: int = 14) -> float:
    if len(bars) < period + 1:
        return float("nan")
    highs = _np(bars, "high")
    lows = _np(bars, "low")
    closes = _np(bars, "close")
    trs = []
    for i in range(1, len(bars)):
        tr = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
        trs.append(tr)
    trs = np.array(trs)
    a = np.mean(trs[:period])
    for i in range(period, len(trs)):
        a = (a * (period - 1) + trs[i]) / period
    return float(a)


def pct(a: float, b: float) -> float:
    if b == 0:
        return 0.0
    return (a - b) / b * 100.0


def position_size(capital: float, risk_per_trade_pct: float, entry: float, stop: float):
    risk_amount = capital * risk_per_trade_pct / 100.0
    per_share_risk = max(entry - stop, 0.01)
    qty = int(risk_amount // per_share_risk)
    return {
        "risk_amount": round(risk_amount, 2),
        "per_share_risk": round(per_share_risk, 2),
        "quantity": max(qty, 0),
        "deploy_value": round(max(qty, 0) * entry, 2),
    }
