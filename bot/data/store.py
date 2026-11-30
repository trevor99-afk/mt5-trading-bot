"""Tick access for the simulator: int64-ns time arrays + bid/ask arrays.

TickStore(symbol) reads the monthly parquet cache lazily and keeps only the few most recently
used months in memory; TickStore(symbol, frame=df) wraps an in-memory frame (tests).

Ticks sharing a timestamp keep their stored (file) order. spread_mult >= 1 widens every quote
symmetrically around its mid (cost stress runs: 1.5 = spread x 1.5).

until (exclusive): ticks at or after it do not exist for this store, and months that start at or
after it are never opened. Used to keep the final holdout out of development runs.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from bot.data.exness_ticks import DEFAULT_CACHE

_EMPTY = (np.array([], np.int64), np.array([], np.float64), np.array([], np.float64))


def ns(t) -> int:
    """Timestamp-like (naive = UTC) -> int nanoseconds since the epoch."""
    t = pd.Timestamp(t)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return int(t.value)


def _month_key(t_ns: int) -> tuple[int, int]:
    d = np.datetime64(int(t_ns), "ns").astype("datetime64[M]").astype(int)   # months since 1970-01
    return 1970 + d // 12, d % 12 + 1



def _next_month(y: int, m: int) -> tuple[int, int]:
    return (y + 1, 1) if m == 12 else (y, m + 1)


def _arrays_from_frame(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if "ts" in df.columns:
        ts = pd.DatetimeIndex(df["ts"])
    elif isinstance(df.index, pd.DatetimeIndex):
        ts = df.index
    else:
        raise ValueError("tick frame needs a 'ts' column or a DatetimeIndex")
    if ts.tz is None:
        raise ValueError("tick timestamps must be tz-aware UTC")
    t = ts.tz_convert("UTC").as_unit("ns").asi8.astype(np.int64)
    bid = df["bid"].to_numpy(np.float64)
    ask = df["ask"].to_numpy(np.float64)
    if len(t) > 1 and (np.diff(t) < 0).any():
        o = np.argsort(t, kind="stable")
        t, bid, ask = t[o], bid[o], ask[o]
    return np.ascontiguousarray(t), np.ascontiguousarray(bid), np.ascontiguousarray(ask)


class TickStore:
    def __init__(self, symbol: str, frame: pd.DataFrame | None = None, spread_mult: float = 1.0,
                 cache_dir: Path | str = DEFAULT_CACHE, max_months: int = 4, until=None):
        if not spread_mult >= 1.0:
            raise ValueError(f"spread_mult must be >= 1 (got {spread_mult}): narrowing spreads flatters costs")
        self.symbol, self.spread_mult = symbol, float(spread_mult)
        self.cache_dir, self.max_months = Path(cache_dir), max(1, int(max_months))
        self.until = None if until is None else ns(until)
        self._frame = None if frame is None else self._widen(*_arrays_from_frame(frame))
        self._months: OrderedDict[tuple[int, int], tuple] = OrderedDict()
        self._available: list[tuple[int, int]] = [] if frame is not None else self._scan_cache()

    # ------------------------------------------------------------------ loading
    def _widen(self, t, bid, ask):
        if self.spread_mult != 1.0:
            mid, half = (bid + ask) / 2, (ask - bid) / 2 * self.spread_mult
            bid, ask = mid - half, mid + half
        return t, bid, ask

    def _scan_cache(self) -> list[tuple[int, int]]:
        d = self.cache_dir / self.symbol
        out = []
        for p in d.glob("????-??.parquet") if d.exists() else []:
            y, m = p.stem.split("-")
            if self.until is None or ns(f"{y}-{m}-01") < self.until:
                out.append((int(y), int(m)))
        return sorted(out)

    def _month(self, y: int, m: int):
        key = (y, m)
        if key in self._months:
            self._months.move_to_end(key)
            return self._months[key]
        p = self.cache_dir / self.symbol / f"{y:04d}-{m:02d}.parquet"
        if not p.exists():
            arrs = _EMPTY
        else:
            arrs = self._widen(*_arrays_from_frame(pq.read_table(p).to_pandas()))
        self._months[key] = arrs
        while len(self._months) > self.max_months:
            self._months.popitem(last=False)
        return arrs

    # ------------------------------------------------------------------ queries
    def slice(self, t0: int, t1: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ticks with t0 <= ts < t1 (ns): (ts int64, bid, ask)."""
        if self.until is not None:
            t1 = min(t1, self.until)
        if t1 <= t0:
            return _EMPTY
        if self._frame is not None:
            t, b, a = self._frame
            i, j = np.searchsorted(t, t0, "left"), np.searchsorted(t, t1, "left")
            return t[i:j], b[i:j], a[i:j]
        if not self._available:
            return _EMPTY
        lo = max(_month_key(max(t0, 0)), self._available[0])
        hi = min(_month_key(t1 - 1), self._available[-1])
        parts = []
        ym = lo
        while ym <= hi:
            if ym in self._available:
                t, b, a = self._month(*ym)
                i, j = np.searchsorted(t, t0, "left"), np.searchsorted(t, t1, "left")
                if j > i:
                    parts.append((t[i:j], b[i:j], a[i:j]))
            ym = _next_month(*ym)
        if not parts:
            return _EMPTY
        if len(parts) == 1:
            return parts[0]
        return tuple(np.concatenate([p[k] for p in parts]) for k in range(3))

    def last_before(self, t: int) -> tuple[int, float, float] | None:
        """Last tick with ts < t: (ts, bid, ask), or None if there is none."""
        if self.until is not None:
            t = min(t, self.until)
        if self._frame is not None:
            ts, b, a = self._frame
            i = int(np.searchsorted(ts, t, "left")) - 1
            return (int(ts[i]), float(b[i]), float(a[i])) if i >= 0 else None
        ym = _month_key(t - 1)
        for key in reversed(self._available):
            if key > ym:
                continue
            ts, b, a = self._month(*key)
            i = int(np.searchsorted(ts, t, "left")) - 1
            if i >= 0:
                return int(ts[i]), float(b[i]), float(a[i])
        return None
