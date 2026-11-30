"""Tick-momentum signal for very short trades (about 1 second), pure logic, no I/O.

bot/live/scalper.py feeds it live quotes; scripts/study_1s_trades.py simulates the same rule on
recorded Exness ticks. Times are seconds on the quote (tick) timeline.

Rule at decision time `now_t`:
    move = mid(latest quote) - mid(last quote at or before now_t - lookback_s)
    momentum: |move| >= k * spread  ->  side = sign(move)
    fade:     |move| >= k * spread  ->  side = -sign(move)
    otherwise no trade (0).
"""

from __future__ import annotations

import statistics
from collections import deque
from dataclasses import dataclass

MODES = ("momentum", "fade")


@dataclass(frozen=True)
class Quote:
    t: float          # tick time, seconds (UTC epoch)
    bid: float
    ask: float

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2

    @property
    def spread(self) -> float:
        return self.ask - self.bid


class QuoteBuffer:
    """Rolling window of distinct quotes, oldest first."""

    def __init__(self, keep_s: float = 3600.0):
        self.keep_s = keep_s
        self.q: deque[Quote] = deque()

    def add(self, quote: Quote) -> bool:
        """Append a quote newer than the last one; repeats and out-of-order quotes are ignored."""
        if self.q and quote.t <= self.q[-1].t:
            return False
        self.q.append(quote)
        while self.q[0].t < quote.t - self.keep_s:
            self.q.popleft()
        return True

    def last(self) -> Quote | None:
        return self.q[-1] if self.q else None

    def at_or_before(self, t: float) -> Quote | None:
        """Price in force at time t: the newest quote with q.t <= t (None if the buffer starts later)."""
        for quote in reversed(self.q):
            if quote.t <= t:
                return quote
        return None

    def span_s(self) -> float:
        return self.q[-1].t - self.q[0].t if self.q else 0.0

    def median_spread(self) -> float | None:
        return statistics.median(q.spread for q in self.q) if self.q else None

    def __len__(self) -> int:
        return len(self.q)


def tick_signal(buf: QuoteBuffer, now_t: float, lookback_s: float, k: float, mode: str = "momentum") -> int:
    """+1 buy, -1 sell, 0 no trade (see module docstring)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    cur, past = buf.last(), buf.at_or_before(now_t - lookback_s)
    if cur is None or past is None or cur.spread <= 0:
        return 0
    move = cur.mid - past.mid
    if move == 0 or abs(move) < k * cur.spread:
        return 0
    side = 1 if move > 0 else -1
    return side if mode == "momentum" else -side
