"""Backtest Lab — deterministic swing backtest over available historical
candles. Clearly separated from live decisions. Respects the engine's
entry/SL/target/holding rules. Never claims point-in-time-verified alpha.
"""

import numpy as np

import indicators as ind
from provider import PROVIDER
from universe import UNIVERSE


def _bt_symbol(symbol: str, hold_max: int = 15):
    bars = PROVIDER.get_bars(symbol)
    closes = ind._np(bars, "close")
    highs = ind._np(bars, "high")
    lows = ind._np(bars, "low")
    trades = []
    i = 55
    n = len(bars)
    while i < n - 1:
        window_c = closes[: i + 1]
        ema20 = ind.ema(window_c, 20)
        sma50 = ind.sma(window_c, 50)
        atr = ind.atr(bars[: i + 1], 14)
        if np.isnan(ema20) or np.isnan(sma50) or np.isnan(atr) or atr <= 0:
            i += 1
            continue
        cmp_ = closes[i]
        recent_high = float(np.max(highs[i - 20 : i]))
        extension = (cmp_ - ema20) / ema20 * 100
        uptrend = cmp_ > ema20 >= sma50
        breakout = cmp_ > recent_high
        if uptrend and breakout and extension <= 3.5:
            entry = float(closes[i + 1] if i + 1 < n else cmp_)  # enter next open proxy
            stop = round(entry - 1.3 * atr, 2)
            t1 = round(entry + 2.4 * atr, 2)
            risk = max(entry - stop, 0.01)
            if (t1 - entry) / risk < 1.5:
                i += 1
                continue
            exit_price, exit_reason, held = entry, "time", 0
            for j in range(i + 1, min(i + 1 + hold_max, n)):
                held = j - i
                if lows[j] <= stop:
                    exit_price, exit_reason = stop, "stop"
                    break
                if highs[j] >= t1:
                    exit_price, exit_reason = t1, "target"
                    break
                exit_price = float(closes[j])
            pnl_pct = (exit_price - entry) / entry * 100
            trades.append({"symbol": symbol, "entry": round(entry, 2), "exit": round(exit_price, 2),
                           "stop": stop, "t1": t1, "held": held, "reason": exit_reason,
                           "pnl_pct": round(pnl_pct, 2)})
            i += held + 1
        else:
            i += 1
    return trades


def run_backtest(symbols: list | None = None, hold_max: int = 15) -> dict:
    syms = symbols or [u["symbol"] for u in UNIVERSE[:30]]
    all_trades = []
    for s in syms:
        try:
            all_trades.extend(_bt_symbol(s, hold_max))
        except Exception:
            continue
    wins = [t for t in all_trades if t["pnl_pct"] > 0]
    losses = [t for t in all_trades if t["pnl_pct"] <= 0]
    n = len(all_trades)
    avg_win = round(float(np.mean([t["pnl_pct"] for t in wins])), 2) if wins else 0.0
    avg_loss = round(float(np.mean([t["pnl_pct"] for t in losses])), 2) if losses else 0.0
    win_rate = round(len(wins) / n * 100, 1) if n else 0.0
    expectancy = round((win_rate / 100) * avg_win + (1 - win_rate / 100) * avg_loss, 2) if n else 0.0
    # equity curve + max drawdown on sequential pnl
    equity, peak, max_dd = 0.0, 0.0, 0.0
    for t in all_trades:
        equity += t["pnl_pct"]
        peak = max(peak, equity)
        max_dd = min(max_dd, equity - peak)
    gross_win = sum(t["pnl_pct"] for t in wins)
    gross_loss = abs(sum(t["pnl_pct"] for t in losses))
    profit_factor = round(gross_win / gross_loss, 2) if gross_loss else None
    return {
        "symbols_tested": len(syms),
        "trades": n,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": win_rate,
        "avg_win_pct": avg_win,
        "avg_loss_pct": avg_loss,
        "expectancy_pct": expectancy,
        "profit_factor": profit_factor,
        "max_drawdown_pct": round(max_dd, 2),
        "hold_max": hold_max,
        "trade_log": all_trades[:100],
        "disclaimer": "Backtest on available historical candles only; not point-in-time verified. Past results do not guarantee future performance.",
    }
