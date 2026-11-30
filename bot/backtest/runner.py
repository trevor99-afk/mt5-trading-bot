"""Glue: cached bars, spread reference, and one-call backtests.

Bars are built per month from the tick cache and cached in data/bars/<symbol>/<tf>/YYYY-MM.parquet
(months start at UTC midnight and every timeframe divides a day, so no bar spans two months).
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from bot.backtest.engine import BacktestResult, Simulator
from bot.backtest.metrics import summarize
from bot.config import load_settings, load_symbols
from bot.data.bars import build_bars
from bot.data.exness_ticks import DEFAULT_CACHE, iter_months, parquet_path
from bot.data.store import TickStore
from bot.strategies.base import Strategy

BARS_CACHE = DEFAULT_CACHE.parent / "bars"
# bump when bot/data/bars.py changes, so stale cached bars are never reused
BARS_VERSION = 1


def utc(t) -> pd.Timestamp:
    """Timestamp-like (naive = UTC, or tz-aware) -> UTC Timestamp."""
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _month_range(start, end) -> list[tuple[int, int]]:
    s, e = utc(start), utc(end) - pd.Timedelta(milliseconds=1)
    return iter_months(f"{s.year}-{s.month:02d}", f"{e.year}-{e.month:02d}")


def load_bars(symbol: str, timeframe: str, start, end, tick_cache: Path = DEFAULT_CACHE,
              bars_cache: Path = BARS_CACHE) -> pd.DataFrame:
    """Bars with start <= open_time < end, building and caching missing months."""
    frames = []
    tf_dir = Path(bars_cache) / f"v{BARS_VERSION}" / symbol / pd.Timedelta(timeframe).isoformat()
    for y, m in _month_range(start, end):
        p = tf_dir / f"{y:04d}-{m:02d}.parquet"
        if not p.exists():
            src = parquet_path(tick_cache, symbol, y, m)
            ticks = pq.read_table(src).to_pandas().set_index("ts")
            p.parent.mkdir(parents=True, exist_ok=True)
            # atomic: parallel runs never see a half-written cache file
            tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
            build_bars(ticks, timeframe).to_parquet(tmp)
            os.replace(tmp, p)
        frames.append(pd.read_parquet(p))
    bars = pd.concat(frames).sort_index()
    s, e = utc(start), utc(end)
    return bars[(bars.index >= s) & (bars.index < e)]


def spread_reference(symbol: str, start, end, window: str = "24h", **kw) -> pd.Series:
    """Typical spread known at each minute: rolling median of 1-minute mean spreads over
    the previous `window`, indexed by the minute bar's CLOSE time (so it uses only the past)."""
    warm = utc(start) - pd.Timedelta(window) - pd.Timedelta(days=3)
    m1 = load_bars(symbol, "1min", warm, end, **kw)
    ref = m1["spread_mean"].rolling(window).median()
    ref.index = m1["close_time"]
    return ref[ref.index >= utc(start)]


def backtest(strategy: Strategy, symbols: list[str], start, end, equity: float = 10_000.0,
             settings: dict | None = None, seed: int = 0, use_spread_filter: bool = True,
             warmup_days: int = 30, tick_end=None) -> tuple[BacktestResult, dict]:
    """tick_end (exclusive): the engine sees no tick at or after it. A trade that would need one
    to close makes the run fail (RuntimeError); None = no limit."""
    settings = settings or load_settings()
    specs = load_symbols()
    warm = utc(start) - pd.Timedelta(days=warmup_days)
    bars = {s: load_bars(s, strategy.timeframe, warm, end) for s in symbols}
    s0, e0 = utc(start), utc(end)
    signals = [sig for sig in strategy.generate(bars) if s0 <= sig.time < e0]
    refs = {s: spread_reference(s, start, end) for s in symbols} if use_spread_filter else None
    mult = float(settings["execution"].get("spread_mult", 1.0))   # cost stress (e.g. 1.5)
    sim = Simulator({s: TickStore(s, spread_mult=mult, until=tick_end) for s in symbols}, specs, settings, equity, refs, seed)
    res = sim.run(signals, s0, e0)
    return res, summarize(res)
