"""Performance summary of a BacktestResult."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from bot.backtest.engine import BacktestResult
from bot.sessions import trading_days_of


def _longest_losing_streak(pnl: np.ndarray) -> int:
    best = cur = 0
    for v in pnl:
        cur = cur + 1 if v < 0 else 0
        best = max(best, cur)
    return best


def summarize(res: BacktestResult, start=None, end=None) -> dict:
    """start/end default to the backtest period stored in the result, so no-trade days
    at the edges and in between count in Sharpe and trades/day."""
    start = res.start if start is None else start
    end = res.end if end is None else end
    t = res.trades
    out: dict = {
        "trades": len(t),
        "initial_equity": res.initial_equity,
        "final_equity": round(res.final_equity, 2),
        "net_profit": round(res.final_equity - res.initial_equity, 2),
        "return_pct": round(100 * (res.final_equity / res.initial_equity - 1), 2),
        "max_dd_mtm_pct": round(res.max_dd_mtm_pct, 2),
        "killed": res.killed,
        "rejections": res.rejections["reason"].value_counts().to_dict() if len(res.rejections) else {},
    }
    if len(t) == 0:
        if start is not None and end is not None:
            days = len(pd.bdate_range(pd.Timestamp(start).date(),
                                      (pd.Timestamp(end) - pd.Timedelta(microseconds=1)).date()))
            out.update(trading_days=days, trades_per_day=0.0)
        return out
    pnl = t["pnl"].to_numpy()
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    gross_loss = -losses.sum()
    days = trading_days_of(pd.DatetimeIndex(t["exit_time"]))
    daily = pd.Series(pnl, index=days).groupby(level=0).sum()
    first = pd.Timestamp(start).date() if start is not None else daily.index.min()
    last = (pd.Timestamp(end) - pd.Timedelta(microseconds=1)).date() if end is not None else daily.index.max()
    # every weekday of the period, plus any day a trade actually closed on (never drop P&L)
    weekdays = sorted(set(pd.bdate_range(first, last).date) | set(daily.index))
    daily = daily.reindex(weekdays, fill_value=0.0)
    eq_start = res.initial_equity + daily.cumsum().shift(fill_value=0.0)
    daily_ret = daily / eq_start
    sd = daily_ret.std(ddof=1)
    realized = np.r_[res.initial_equity, t["equity_after"].to_numpy()]
    peak = np.maximum.accumulate(realized)
    out.update({
        "win_rate_pct": round(100 * len(wins) / len(pnl), 1),
        "profit_factor": round(wins.sum() / gross_loss, 3) if gross_loss > 0 else math.inf,
        "avg_r": round(float(t["r"].mean()), 3),
        # per-trade Sharpe in R units (used by the deflated Sharpe ratio across trials)
        "sharpe_r": round(float(t["r"].mean() / t["r"].std(ddof=1)), 4) if len(t) > 1 and t["r"].std(ddof=1) > 0 else math.nan,
        "expectancy_usd": round(float(pnl.mean()), 2),
        "avg_win_usd": round(float(wins.mean()), 2) if len(wins) else 0.0,
        "avg_loss_usd": round(float(losses.mean()), 2) if len(losses) else 0.0,
        "max_dd_realized_pct": round(float(100 * ((peak - realized) / peak).max()), 2),
        "sharpe_daily_ann": round(float(daily_ret.mean() / sd * math.sqrt(252)), 2) if sd > 0 else math.nan,
        "trading_days": len(weekdays),
        "trades_per_day": round(len(t) / max(len(weekdays), 1), 2),
        "longest_losing_streak": _longest_losing_streak(pnl),
        "exit_reasons": t["reason"].value_counts().to_dict(),
        "commission_usd": round(float(t["commission"].sum()), 2),
    })
    return out
