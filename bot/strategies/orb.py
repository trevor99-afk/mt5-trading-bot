"""Session opening-range breakout (ORB).

For each trading day:
1. The opening range = high/low of the bars in [session open, open + range_minutes).
2. Skip the day if the range is abnormally wide or narrow versus the median of the
   previous `lookback_days` ranges (news days / dead days). Past days only.
3. After the range is complete, the first bar that CLOSES beyond the range by
   `buffer_frac` x range width triggers one trade in that direction:
   stop at the opposite side of the range (or at the range middle if stop='mid'),
   target at `tp_r` x the actual fill risk, time exit at the session end.
4. At most one trade per session per day.

All times are wall-clock in the session's own zone (DST-safe), see bot.sessions.
"""

from __future__ import annotations

from datetime import time, timedelta

import numpy as np
import pandas as pd

from bot.sessions import LONDON, NEW_YORK, to_utc, trading_days_of
from bot.strategies.base import Signal, Strategy

SESSIONS = {
    "london": (LONDON, time(8, 0), time(16, 0)),
    "new_york": (NEW_YORK, time(8, 0), time(15, 30)),
}


class OpeningRangeBreakout(Strategy):
    name = "orb"

    def __init__(self, symbols=("XAUUSDm",), session="london", timeframe="5min", range_minutes=30,
                 buffer_frac=0.1, stop="opposite", tp_r=1.5, lookback_days=20,
                 min_width_ratio=0.5, max_width_ratio=2.0, last_entry_minutes=180):
        super().__init__(symbols=list(symbols), session=session, timeframe=timeframe,
                         range_minutes=range_minutes, buffer_frac=buffer_frac, stop=stop, tp_r=tp_r,
                         lookback_days=lookback_days, min_width_ratio=min_width_ratio,
                         max_width_ratio=max_width_ratio, last_entry_minutes=last_entry_minutes)
        if session not in SESSIONS:
            raise ValueError(f"session must be one of {list(SESSIONS)}")
        if stop not in ("opposite", "mid"):
            raise ValueError("stop must be 'opposite' or 'mid'")
        self.timeframe = timeframe
        self.p = self.params

    def generate(self, bars: dict[str, pd.DataFrame]) -> list[Signal]:
        out: list[Signal] = []
        for sym in self.p["symbols"]:
            if sym in bars and len(bars[sym]):
                out.extend(self._symbol(sym, bars[sym]))
        return sorted(out, key=lambda s: (s.time, s.symbol))

    def _symbol(self, sym: str, b: pd.DataFrame) -> list[Signal]:
        p = self.p
        tz, t_open, t_end = SESSIONS[p["session"]]
        days = trading_days_of(b.index)
        widths: list[float] = []      # completed opening ranges of previous days
        signals: list[Signal] = []
        for day in pd.unique(np.asarray(days)):
            if day.weekday() >= 5:
                continue
            open_utc = to_utc(day, t_open, tz)
            range_end = open_utc + pd.Timedelta(minutes=p["range_minutes"])
            last_entry = open_utc + pd.Timedelta(minutes=p["last_entry_minutes"])
            sess_end = to_utc(day, t_end, tz)
            day_bars = b.loc[(b.index >= open_utc) & (b.index < sess_end)]
            rng = day_bars.loc[day_bars.index < range_end]
            # need a complete range: every bar present (a data hole would fake the high/low)
            expected = int(pd.Timedelta(minutes=p["range_minutes"]) / pd.Timedelta(self.timeframe))
            if len(rng) != expected or rng["close_time"].iloc[-1] != range_end:
                continue
            hi, lo = float(rng["high"].max()), float(rng["low"].min())
            width = hi - lo
            hist = widths[-p["lookback_days"]:]
            widths.append(width)
            if len(hist) < p["lookback_days"] or width <= 0:
                continue
            med = float(np.median(hist))
            if not (p["min_width_ratio"] * med <= width <= p["max_width_ratio"] * med):
                continue
            buf = p["buffer_frac"] * width
            after = day_bars.loc[(day_bars.index >= range_end) & (day_bars["close_time"] <= last_entry)]
            up = after["close"] > hi + buf
            dn = after["close"] < lo - buf
            first_up = after.index[up.to_numpy()][0] if up.any() else None
            first_dn = after.index[dn.to_numpy()][0] if dn.any() else None
            if first_up is None and first_dn is None:
                continue
            if first_dn is None or (first_up is not None and first_up < first_dn):
                side, bar = 1, after.loc[first_up]
                sl = lo if p["stop"] == "opposite" else (hi + lo) / 2
            else:
                side, bar = -1, after.loc[first_dn]
                sl = hi if p["stop"] == "opposite" else (hi + lo) / 2
            signals.append(Signal(sym, side, bar["close_time"], sl, tp_r=p["tp_r"], exit_at=sess_end,
                                  tag=f"orb_{p['session']}"))
        return signals
