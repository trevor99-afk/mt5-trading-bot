"""Daily trend (Claude's proposal, 2026-11-30): one trade per day with the multi-week trend.

Idea, from published work and fixed before any result was seen: prices trend over weeks to months
(time-series momentum, Moskowitz, Ooi & Pedersen 2012). One trade a day, held most of the day, pays one
spread against a whole day's range, so costs are small. Both directions, same rule; no take-profit.

For each trading day D (17:00 New York to 17:00 New York):
1. Direction = sign(close of D-1 minus close of the trading day `lookback` days before D-1).
2. Entry when the bar closing at 19:00 New York (one hour after gold reopens) has closed.
3. Stop = `stop_atr` x average daily range of the previous 20 trading days, from that bar's close.
4. Exit at the stop or at the daily flat deadline (before the rollover, so no swap).
"""

from __future__ import annotations

from datetime import time, timedelta

import numpy as np
import pandas as pd

from bot.sessions import NEW_YORK, to_utc, trading_days_of
from bot.strategies.base import Signal, Strategy

ENTRY_AT = time(19, 0)         # New York, on the calendar day before trading day D
ATR_DAYS = 20
MIN_DAY_BARS = 12              # a trading day with fewer hourly bars (holiday, outage) is not counted


class DailyTrend(Strategy):
    name = "daily_trend"
    timeframe = "1h"

    def __init__(self, symbols=("XAUUSDm",), lookback=60, stop_atr=1.5):
        super().__init__(symbols=list(symbols), lookback=lookback, stop_atr=stop_atr)
        if int(lookback) < 1 or not stop_atr > 0:
            raise ValueError("lookback must be >= 1 and stop_atr > 0")

    def generate(self, bars: dict[str, pd.DataFrame]) -> list[Signal]:
        out: list[Signal] = []
        for sym in self.params["symbols"]:
            if sym in bars and len(bars[sym]):
                out.extend(self._symbol(sym, bars[sym]))
        return sorted(out, key=lambda s: (s.time, s.symbol))

    def _symbol(self, sym: str, b: pd.DataFrame) -> list[Signal]:
        n, k = int(self.params["lookback"]), float(self.params["stop_atr"])
        day = np.asarray(trading_days_of(b.index))
        g = b.groupby(day)
        daily = pd.DataFrame({"high": g["high"].max(), "low": g["low"].min(), "close": g["close"].last(), "bars": g.size()})
        daily = daily[[d.weekday() < 5 for d in daily.index]]
        daily = daily[daily["bars"] >= MIN_DAY_BARS]
        closes, ranges, days = daily["close"].to_numpy(), (daily["high"] - daily["low"]).to_numpy(), list(daily.index)
        by_close = pd.Series(b["close"].to_numpy(), index=b["close_time"])
        signals = []
        for d in pd.unique(day):
            if d.weekday() >= 5:
                continue
            t = to_utc(d - timedelta(days=1), ENTRY_AT, NEW_YORK)
            if t not in by_close.index:
                continue
            past = int(np.searchsorted(days, d))                 # complete trading days before d
            if past < max(n + 1, ATR_DAYS):
                continue
            move = closes[past - 1] - closes[past - 1 - n]
            if move == 0:
                continue
            side = 1 if move > 0 else -1
            stop = float(by_close[t]) - side * k * float(ranges[past - ATR_DAYS:past].mean())
            if stop > 0:
                signals.append(Signal(sym, side, t, stop, tag=f"trend{n}"))
        return signals
