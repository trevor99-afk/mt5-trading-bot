"""Trend pullback: higher-timeframe EMA trend filter + M5 pullback entry.

For each trading day, inside one session window (bot.sessions.LONDON_SESSION or
NEW_YORK_SESSION, wall-clock in the session's own zone, DST-safe):

1. Trend (higher timeframe `htf`, default 1h). The same closed 5-min bars are grouped into
   htf buckets aligned to UTC midnight (bucket close = last 5-min close in it). A decision
   bar closing at t reads only the bucket that ended last, at floor(t, htf): a still-forming
   hour is never used, and if that hour has no data there is no trade. A partial hour (data
   hole, the daily break) counts with its last available close, as MT5's own H1 bars do;
   requiring full coverage would leave gaps in the EMA and silently skip days (Copilot review
   2026-11-28 suggested dropping them; kept by decision).
   Uptrend: that bucket's close > EMA(htf_ema) of bucket closes, and the EMA is higher than
   `htf_slope_bars` buckets earlier. Downtrend: the mirror. Anything else: no trade.
2. Pullback entry (M5). Long, in an uptrend: 1..max_pullback_bars consecutive bars closed at
   or under the fast EMA(fast_ema) of M5 closes, then the decision bar closes back above it.
   Short, in a downtrend: the mirror. A longer run under the EMA is a reversal, not a
   pullback. The previous bar must be the directly preceding bar (no data hole).
3. Stop (mandatory): long = lowest bid low of the last `swing_bars` bars (decision bar
   included) - atr_buffer x ATR(atr_bars); short = highest ASK high of those bars +
   atr_buffer x ATR (a short's stop triggers on the ask). The stop must be on the correct
   side of the decision bar's close (bid for longs, ask for shorts), else no trigger.
   Target at `tp_r` x the actual fill risk; time exit at the session end.
4. Entries only from bars with open_time >= session start and close_time <= session start +
   last_entry_minutes; at most one trade per symbol per session day (the first trigger).

Every value at decision bar t uses only bars with close_time <= t (EMAs and rolling windows
are causal; see check_no_lookahead in the tests).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bot.sessions import LONDON_SESSION, NEW_YORK_SESSION, trading_days_of
from bot.strategies.base import Signal, Strategy

SESSIONS = {"london": LONDON_SESSION, "new_york": NEW_YORK_SESSION}
_DAY = pd.Timedelta(days=1)
_INT_PARAMS = ("htf_ema", "htf_slope_bars", "fast_ema", "max_pullback_bars", "swing_bars",
               "atr_bars", "last_entry_minutes")


def _run_length(flag: np.ndarray) -> np.ndarray:
    """Number of consecutive True values ending at each position (0 where False)."""
    pos = np.arange(len(flag))
    last_false = np.maximum.accumulate(np.where(flag, -1, pos))
    return pos - last_false


class TrendPullback(Strategy):
    name = "pullback"

    def __init__(self, symbols=("XAUUSDm",), session="london", timeframe="5min", htf="1h",
                 htf_ema=50, htf_slope_bars=5, fast_ema=20, max_pullback_bars=12, swing_bars=10,
                 atr_bars=14, atr_buffer=0.25, tp_r=2.0, last_entry_minutes=360):
        super().__init__(symbols=list(symbols), session=session, timeframe=timeframe, htf=htf,
                         htf_ema=htf_ema, htf_slope_bars=htf_slope_bars, fast_ema=fast_ema,
                         max_pullback_bars=max_pullback_bars, swing_bars=swing_bars,
                         atr_bars=atr_bars, atr_buffer=atr_buffer, tp_r=tp_r,
                         last_entry_minutes=last_entry_minutes)
        if session not in SESSIONS:
            raise ValueError(f"session must be one of {list(SESSIONS)}")
        tf, h = pd.Timedelta(timeframe), pd.Timedelta(htf)
        if tf <= pd.Timedelta(0) or _DAY % tf or h <= tf or h % tf or _DAY % h:
            raise ValueError("htf must be a multiple of timeframe, and both must divide one day")
        for k in _INT_PARAMS:
            if int(self.params[k]) != self.params[k] or self.params[k] < 1:
                raise ValueError(f"{k} must be a positive integer")
        if not atr_buffer >= 0:
            raise ValueError("atr_buffer must be >= 0")
        if not tp_r > 0:
            raise ValueError("tp_r must be > 0")
        self.timeframe = timeframe
        self.p = self.params

    def generate(self, bars: dict[str, pd.DataFrame]) -> list[Signal]:
        out: list[Signal] = []
        for sym in self.p["symbols"]:
            if sym in bars and len(bars[sym]):
                out.extend(self._symbol(sym, bars[sym]))
        return sorted(out, key=lambda s: (s.time, s.symbol))

    def features(self, b: pd.DataFrame) -> pd.DataFrame:
        """Per-bar indicators and raw triggers (index = open_time). Row t uses only bars with
        close_time <= close_time[t]. `side` is the in-trend trigger with a valid stop
        (+1 / -1 / 0), before the session window and the one-per-day cap."""
        p = self.p
        close, high, low = b["close"], b["high"], b["low"]
        t_open = b.index.as_unit("ns").asi8
        t_close = pd.DatetimeIndex(b["close_time"]).as_unit("ns").asi8

        # higher-timeframe trend from fully closed htf buckets only
        h = pd.Timedelta(p["htf"]).value
        h_close = close.groupby(t_open // h * h).last()        # index: bucket open (ns)
        h_ema = h_close.ewm(span=p["htf_ema"], adjust=False, min_periods=p["htf_ema"]).mean()
        h_slope = h_ema - h_ema.shift(p["htf_slope_bars"])
        h_trend = pd.Series(np.select([(h_close > h_ema) & (h_slope > 0),
                                       (h_close < h_ema) & (h_slope < 0)], [1, -1], 0),
                            index=h_close.index)
        last_closed = t_close // h * h - h                     # bucket that ended at floor(t, htf)
        trend = h_trend.reindex(last_closed).fillna(0).to_numpy().astype(int)

        # M5 pullback: short run of closes at/under (over) the fast EMA, then a close back across
        ema = close.ewm(span=p["fast_ema"], adjust=False, min_periods=p["fast_ema"]).mean()
        c, e = close.to_numpy(float), ema.to_numpy(float)
        valid = ~np.isnan(e)
        run_under = _run_length(valid & (c <= e))
        run_over = _run_length(valid & (c >= e))
        prev_under = np.r_[0, run_under[:-1]]
        prev_over = np.r_[0, run_over[:-1]]
        contiguous = np.r_[False, t_close[:-1] == t_open[1:]]
        n_max = p["max_pullback_bars"]
        long_trig = valid & (c > e) & (prev_under >= 1) & (prev_under <= n_max) & contiguous
        short_trig = valid & (c < e) & (prev_over >= 1) & (prev_over <= n_max) & contiguous

        # stops: swing extreme over the last swing_bars bars +/- an ATR buffer
        prev_close = close.shift(1)
        tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()],
                       axis=1).max(axis=1)
        atr = tr.rolling(p["atr_bars"], min_periods=p["atr_bars"]).mean()
        swing_low = low.rolling(p["swing_bars"], min_periods=p["swing_bars"]).min()
        swing_high = b["ask_high"].rolling(p["swing_bars"], min_periods=p["swing_bars"]).max()
        long_stop = (swing_low - p["atr_buffer"] * atr).to_numpy(float)
        short_stop = (swing_high + p["atr_buffer"] * atr).to_numpy(float)
        ok_atr = (atr > 0).to_numpy()
        long_ok = ok_atr & (long_stop > 0) & (long_stop < c)
        short_ok = ok_atr & (short_stop > b["ask_close"].to_numpy(float))

        side = np.where(long_trig & (trend == 1) & long_ok, 1,
                        np.where(short_trig & (trend == -1) & short_ok, -1, 0))
        return pd.DataFrame({"trend": trend, "ema_fast": e, "atr": atr.to_numpy(float),
                             "long_trigger": long_trig, "short_trigger": short_trig,
                             "long_stop": long_stop, "short_stop": short_stop, "side": side},
                            index=b.index)

    def _symbol(self, sym: str, b: pd.DataFrame) -> list[Signal]:
        p = self.p
        if not b.index.is_monotonic_increasing:
            b = b.sort_index()
        sess = SESSIONS[p["session"]]
        f = self.features(b)
        cand = np.flatnonzero(f["side"].to_numpy() != 0)
        if not len(cand):
            return []
        cand_open = b.index.as_unit("ns").asi8[cand]
        cand_close = pd.DatetimeIndex(b["close_time"]).as_unit("ns").asi8[cand]
        signals: list[Signal] = []
        for day in pd.unique(np.asarray(trading_days_of(b.index))):
            if day.weekday() >= 5:
                continue
            start, end = sess.window_utc(day)
            last_entry = min(start + pd.Timedelta(minutes=p["last_entry_minutes"]), end)
            i = int(np.searchsorted(cand_open, start.value, side="left"))
            if i >= len(cand) or cand_close[i] > last_entry.value:
                continue                                   # no trigger inside today's window
            k = cand[i]
            side = int(f["side"].iat[k])
            sl = float(f["long_stop"].iat[k] if side == 1 else f["short_stop"].iat[k])
            signals.append(Signal(sym, side, b["close_time"].iat[k], sl, tp_r=p["tp_r"],
                                  exit_at=end, tag=f"pullback_{p['session']}"))
        return signals
