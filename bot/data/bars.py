"""Ticks -> bars.

A bar [t, t + tf) is left-closed and labelled by its open time t (index "open_time"); bars are
aligned to UTC midnight, so the timeframe must divide one day. Intervals without ticks produce
no bar. Columns: bid OHLC (open/high/low/close), ask OHLC (ask_open..ask_close), spread_mean,
spread_max, spread_min, tick_count and close_time = t + tf. A bar is only usable once a tick
at or after close_time exists (strategies get closed bars only; see bot/strategies/base.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DAY_NS = 86_400 * 10**9
COLUMNS = ["open", "high", "low", "close", "ask_open", "ask_high", "ask_low", "ask_close",
           "spread_mean", "spread_max", "spread_min", "tick_count", "close_time"]


def _tf_ns(timeframe: str) -> int:
    try:
        tf = int(pd.Timedelta(timeframe).value)
    except (ValueError, TypeError) as e:
        raise ValueError(f"bad timeframe {timeframe!r}") from e
    if tf <= 0 or DAY_NS % tf:
        raise ValueError(f"timeframe {timeframe!r} must be positive and divide one day")
    return tf


def _empty(tf_ns: int) -> pd.DataFrame:
    df = pd.DataFrame({c: pd.Series(dtype="float64") for c in COLUMNS[:-2]})
    df["tick_count"] = pd.Series(dtype="int64")
    df["close_time"] = pd.Series(dtype="datetime64[ns, UTC]")
    df.index = pd.DatetimeIndex([], tz="UTC", name="open_time")
    return df


def build_bars(ticks: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """ticks: tz-aware DatetimeIndex + bid/ask columns (stored order kept for equal timestamps)."""
    tf = _tf_ns(timeframe)
    idx = ticks.index
    if not isinstance(idx, pd.DatetimeIndex) or idx.tz is None:
        raise ValueError("ticks need a tz-aware (UTC) DatetimeIndex")
    if len(ticks) == 0:
        return _empty(tf)
    t = idx.tz_convert("UTC").as_unit("ns").asi8
    bid = ticks["bid"].to_numpy(np.float64)
    ask = ticks["ask"].to_numpy(np.float64)
    if (np.diff(t) < 0).any():
        o = np.argsort(t, kind="stable")
        t, bid, ask = t[o], bid[o], ask[o]
    key = t // tf                                 # epoch is UTC midnight and tf divides a day
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    ends = np.r_[starts[1:], len(t)] - 1
    spread = ask - bid
    counts = np.diff(np.r_[starts, len(t)])
    open_ns = key[starts] * tf
    out = pd.DataFrame({
        "open": bid[starts], "high": np.maximum.reduceat(bid, starts),
        "low": np.minimum.reduceat(bid, starts), "close": bid[ends],
        "ask_open": ask[starts], "ask_high": np.maximum.reduceat(ask, starts),
        "ask_low": np.minimum.reduceat(ask, starts), "ask_close": ask[ends],
        "spread_mean": np.add.reduceat(spread, starts) / counts,
        "spread_max": np.maximum.reduceat(spread, starts),
        "spread_min": np.minimum.reduceat(spread, starts),
        "tick_count": counts.astype(np.int64),
    }, index=pd.DatetimeIndex(pd.to_datetime(open_ns, unit="ns", utc=True), name="open_time"))
    out["close_time"] = out.index + pd.Timedelta(tf, unit="ns")
    return out
