"""Backtest engine + metrics."""
import numpy as np
import pandas as pd

def run_backtest(dates, spy_ret, position, cost_bps=5.0, start_equity=100.0):
    """
    position[t] is the position HELD during day t (decided at t-1 close).
    Returns equity curve, strategy returns (net of costs), drawdown series.
    """
    pos = np.asarray(position, dtype=float)
    ret = np.asarray(spy_ret, dtype=float)
    # transaction cost on position change
    dpos = np.abs(np.diff(pos, prepend=pos[0]))
    cost = dpos * (cost_bps / 10000.0)
    strat_ret = pos * ret - cost
    equity = start_equity * np.cumprod(1 + strat_ret)
    # drawdown
    running_max = np.maximum.accumulate(equity)
    drawdown = (equity - running_max) / running_max
    return equity, strat_ret, drawdown

def metrics(dates, equity, strat_ret, spy_ret, position):
    dates = pd.DatetimeIndex(dates)
    n = len(strat_ret)
    years = max((dates[-1] - dates[0]).days / 365.25, 0.01)
    total_ret = equity[-1] / equity[0] - 1
    cagr = (equity[-1] / equity[0]) ** (1 / years) - 1
    vol = np.std(strat_ret, ddof=1) * np.sqrt(252) if n > 1 else 0.0
    # Sharpe (rf=0 for simplicity, also report rf=2%)
    sharpe = np.mean(strat_ret) / (np.std(strat_ret, ddof=1) + 1e-12) * np.sqrt(252) if n > 1 else 0.0
    downside = strat_ret[strat_ret < 0]
    sortino = np.mean(strat_ret) / (np.std(downside, ddof=1) + 1e-12) * np.sqrt(252) if len(downside) > 1 else 0.0
    running_max = np.maximum.accumulate(equity)
    dd = (equity - running_max) / running_max
    max_dd = dd.min()
    calmar = cagr / abs(max_dd) if max_dd != 0 else 0.0
    # Buy & hold for same window
    bh_equity = 100 * np.cumprod(1 + spy_ret)
    bh_total = bh_equity[-1] / bh_equity[0] - 1
    bh_rmax = np.maximum.accumulate(bh_equity)
    bh_dd = (bh_equity - bh_rmax) / bh_rmax
    bh_max_dd = bh_dd.min()
    exposure = np.mean(np.abs(position))
    turnover = np.mean(np.abs(np.diff(position, prepend=position[0]))) * 252
    # win rate (days with position>0 and ret>0)
    mask = np.abs(position) > 0.01
    win_rate = np.mean(strat_ret[mask] > 0) if mask.sum() > 0 else 0.0
    return {
        'Total Return': total_ret,
        'CAGR': cagr,
        'Volatility (ann.)': vol,
        'Sharpe': sharpe,
        'Sortino': sortino,
        'Max Drawdown': max_dd,
        'Calmar': calmar,
        'Exposure': exposure,
        'Turnover (ann.)': turnover,
        'Win Rate (invested days)': win_rate,
        'Buy&Hold Total Return': bh_total,
        'Buy&Hold Max Drawdown': bh_max_dd,
        'Final Equity (from 100)': equity[-1],
        'Days': n,
        'Years': years,
    }

def window_metrics(dates, equity, strat_ret, spy_ret, position, start, end):
    dates = pd.DatetimeIndex(dates)
    mask = (dates >= start) & (dates <= end)
    if mask.sum() < 5:
        return None
    eq = equity[mask]
    # rebase equity to 100 at window start for window return
    eq_rebased = eq / eq[0] * 100 if eq[0] != 0 else eq
    sr = strat_ret[mask]
    pr = spy_ret[mask]
    pos = position[mask]
    m = metrics(dates[mask], eq_rebased, sr, pr, pos)
    # window max drawdown from rebased equity
    rmax = np.maximum.accumulate(eq_rebased)
    m['Window Max Drawdown'] = ((eq_rebased - rmax) / rmax).min()
    m['Window Return'] = eq_rebased[-1] / 100 - 1
    return m
