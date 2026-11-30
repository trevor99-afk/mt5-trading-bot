"""Daily Pivot (owner's IFC Markets strategy book, p.20; written by Copilot, reviewed by Claude).

Levels, from the PREVIOUS trading day (17:00 New York rollover to rollover) that has bars,
on bid prices:  P = (H + L + C) / 3,  R1 = 2P - L,  S1 = 2P - H,  R2 = P + (H - L),  S2 = P - (H - L).
They are fixed before the session opens, so no signal can depend on the future.

Inside one session window (bot.sessions LONDON_SESSION 08:00-16:30 London or NEW_YORK_SESSION
08:00-16:00 New York, DST-safe), on closed 5-min bars, the first trigger of the day only:
- mode="fade" (book: "buy at the day's low, sell at the high"; also its range/fading ideas):
  long when a bar's low <= S1 and it closes back above S1, stop S2, take-profit P;
  short when a bar's high >= R1 and it closes back below R1, stop R2, take-profit P.
- mode="breakout" (the book's momentum idea): long when a bar closes above R1 after the
  previous bar closed at or below it, stop P, take-profit R2; short mirror through S1, stop P,
  take-profit S2.
A trigger counts only if stop and take-profit are on the correct sides of the decision close.
Rules are pre-registered (no tuning); time exit at the session end.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bot.sessions import LONDON_SESSION, NEW_YORK_SESSION, trading_days_of
from bot.strategies.base import Signal, Strategy

SESSIONS = {"london": LONDON_SESSION, "new_york": NEW_YORK_SESSION}


def pivot_levels(high: float, low: float, close: float) -> dict[str, float]:
    """Return the standard daily pivot and S1/R1/S2/R2 levels."""
    p = (high + low + close) / 3.0
    width = high - low
    return {"P": p, "R1": 2.0 * p - low, "S1": 2.0 * p - high, "R2": p + width, "S2": p - width}


class DailyPivot(Strategy):
    name = "daily_pivot"

    def __init__(self, symbols=("XAUUSDm",), session="london", timeframe="5min", mode="fade"):
        super().__init__(symbols=list(symbols), session=session, timeframe=timeframe, mode=mode)
        if session not in SESSIONS:
            raise ValueError(f"session must be one of {list(SESSIONS)}")
        if mode not in ("fade", "breakout"):
            raise ValueError("mode must be 'fade' or 'breakout'")
        self.timeframe = timeframe
        self.p = self.params

    def generate(self, bars: dict[str, pd.DataFrame]) -> list[Signal]:
        out: list[Signal] = []
        for sym in self.p["symbols"]:
            if sym in bars and len(bars[sym]):
                out.extend(self._symbol(sym, bars[sym]))
        return sorted(out, key=lambda s: (s.time, s.symbol))

    def _trigger(self, pos: int, cl, hi, lo, lv: dict) -> tuple[int, float, float] | None:
        """(side, stop, take_profit) if bar `pos` triggers, else None. Long wins a tie."""
        c = cl[pos]
        if self.p["mode"] == "fade":
            if lo[pos] <= lv["S1"] < c and lv["S2"] < c < lv["P"]:
                return 1, lv["S2"], lv["P"]
            if hi[pos] >= lv["R1"] > c and lv["R2"] > c > lv["P"]:
                return -1, lv["R2"], lv["P"]
            return None
        if pos == 0:
            return None
        prev = cl[pos - 1]
        if prev <= lv["R1"] < c and lv["P"] < c < lv["R2"]:
            return 1, lv["P"], lv["R2"]
        if prev >= lv["S1"] > c and lv["P"] > c > lv["S2"]:
            return -1, lv["P"], lv["S2"]
        return None

    def _symbol(self, sym: str, b: pd.DataFrame) -> list[Signal]:
        if not b.index.is_monotonic_increasing:
            b = b.sort_index()
        sess = SESSIONS[self.p["session"]]
        days = np.asarray(trading_days_of(b.index))
        # the trading day never decreases with time, so each day is one contiguous block
        starts = np.flatnonzero(np.r_[True, days[1:] != days[:-1]])
        ends = np.r_[starts[1:], len(b)]
        t_open = b.index.as_unit("ns").asi8
        t_close = pd.DatetimeIndex(b["close_time"]).as_unit("ns").asi8
        hi, lo, cl = (b[c].to_numpy(float) for c in ("high", "low", "close"))
        close_time = b["close_time"]
        signals: list[Signal] = []
        for k in range(1, len(starts)):            # the first day has no previous day
            day = days[starts[k]]
            if day.weekday() >= 5:
                continue
            start, end = sess.window_utc(day)
            ps, pe = starts[k - 1], ends[k - 1]
            done = t_close[ps:pe] <= start.value    # guard: previous-day bars closed before the session
            if not done.any():
                continue
            H, L = hi[ps:pe][done].max(), lo[ps:pe][done].min()
            C = cl[ps:pe][done][-1]
            if H == L:
                continue
            lv = pivot_levels(H, L, C)
            pos = starts[k] + int(np.searchsorted(t_open[starts[k]:ends[k]], start.value, "left"))
            while pos < ends[k] and t_open[pos] < end.value and t_close[pos] <= end.value:
                hit = self._trigger(pos, cl, hi, lo, lv)
                if hit:
                    side, stop, tp = hit
                    signals.append(Signal(sym, side, close_time.iat[pos], float(stop), take_profit=float(tp),
                                          exit_at=end, tag=f"daily_pivot_{self.p['session']}_{self.p['mode']}"))
                    break
                pos += 1
        return signals
