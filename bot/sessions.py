"""DST-aware market clock for forex/gold day trading.

Key convention (FX market standard, also Exness's daily rollover):
the trading day ends at 17:00 America/New_York. That is 21:00 UTC while the US is
on daylight time and 22:00 UTC in winter, so it must never be hard-coded in UTC.

Trading day D runs from 17:00 New York on D-1 to 17:00 New York on D.
Sessions (London, New York, ...) are defined as wall-clock times in their own zone,
so the London open stays at 08:00 London time through every DST change, including
the weeks where the US and UK clocks change on different dates.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

UTC = ZoneInfo("UTC")
NEW_YORK = ZoneInfo("America/New_York")
LONDON = ZoneInfo("Europe/London")
ROLLOVER_LOCAL = time(17, 0)  # New York


def to_utc(day: date, at: time, tz: ZoneInfo) -> pd.Timestamp:
    """Wall-clock time `at` on calendar date `day` in zone `tz`, as a UTC Timestamp."""
    return pd.Timestamp(datetime.combine(day, at, tzinfo=tz)).tz_convert(UTC)


def rollover_utc(trading_day: date) -> pd.Timestamp:
    """End of trading day `trading_day`: 17:00 New York on that date, in UTC."""
    return to_utc(trading_day, ROLLOVER_LOCAL, NEW_YORK)


def trading_day_of(ts) -> date:
    """Trading day a UTC timestamp belongs to (rolls over at 17:00 New York)."""
    ny = pd.Timestamp(ts).tz_convert(NEW_YORK)
    return (ny + pd.Timedelta(hours=7)).date()


def trading_days_of(index: pd.DatetimeIndex) -> pd.Index:
    """Vectorised trading_day_of for a UTC DatetimeIndex (returns datetime.date values)."""
    ny = index.tz_convert(NEW_YORK)
    return pd.Index((ny + pd.Timedelta(hours=7)).date, name="trading_day")


@dataclass(frozen=True)
class Session:
    """A daily window in a named zone, e.g. Session('london', LONDON, time(8), time(12))."""

    name: str
    tz: ZoneInfo
    start: time
    end: time

    def window_utc(self, day: date) -> tuple[pd.Timestamp, pd.Timestamp]:
        start = to_utc(day, self.start, self.tz)
        end_day = day if self.end > self.start else day + timedelta(days=1)
        return start, to_utc(end_day, self.end, self.tz)


LONDON_SESSION = Session("london", LONDON, time(8, 0), time(16, 30))
NEW_YORK_SESSION = Session("new_york", NEW_YORK, time(8, 0), time(16, 0))


def flat_deadline_utc(trading_day: date, buffer_minutes: int = 15,
                      friday_buffer_minutes: int = 30) -> pd.Timestamp:
    """Latest time a day-trading position may stay open on `trading_day`.

    `buffer_minutes` before the 17:00 New York rollover (spreads widen around it);
    a larger buffer on Fridays, before the weekly close.
    """
    buf = friday_buffer_minutes if trading_day.weekday() == 4 else buffer_minutes
    return rollover_utc(trading_day) - pd.Timedelta(minutes=buf)


def is_weekday_trading_day(trading_day: date) -> bool:
    """FX trading days are Monday..Friday (Sunday evening ticks belong to Monday)."""
    return trading_day.weekday() < 5
