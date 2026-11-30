"""Strategy interface.

A strategy turns CLOSED bars into Signals. It never sees ticks, fills, equity or
positions: the simulator (or live executor) and the risk engine own all of that.

Signal.time is the close time of the bar the decision was made on. The order
reaches the market at time + latency and fills on the first tick after that.

`check_no_lookahead` re-runs a strategy on truncated history and verifies that
every signal it emitted on the full history also appears, identically, when the
future is cut off. Every strategy must pass it in its tests.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import pandas as pd


@dataclass(frozen=True)
class Signal:
    symbol: str
    side: int                       # +1 buy, -1 sell
    time: pd.Timestamp              # close time of the decision bar (UTC)
    stop_loss: float                # absolute price; mandatory
    take_profit: float | None = None
    tp_r: float | None = None       # or: TP at this multiple of the actual fill risk
    exit_at: pd.Timestamp | None = None  # optional time exit (the flat deadline always applies)
    tag: str = ""

    def __post_init__(self):
        if self.side not in (1, -1):
            raise ValueError("side must be +1 or -1")
        if self.stop_loss is None or not self.stop_loss > 0:
            raise ValueError("every signal needs a positive stop_loss")
        if self.take_profit is not None and self.tp_r is not None:
            raise ValueError("give take_profit or tp_r, not both")


class Strategy(ABC):
    name: str = "strategy"
    timeframe: str = "5min"

    def __init__(self, **params):
        self.params = params

    @abstractmethod
    def generate(self, bars: dict[str, pd.DataFrame]) -> list[Signal]:
        """bars: symbol -> closed bars (see bot.data.bars). Return signals sorted by time."""

    def describe(self) -> dict:
        return {"name": self.name, "timeframe": self.timeframe, **self.params}


def check_no_lookahead(strategy: Strategy, bars: dict[str, pd.DataFrame], cutoffs: list) -> None:
    """Raise AssertionError if any signal depends on bars that closed after it."""
    full = strategy.generate(bars)
    for cut in cutoffs:
        cut = pd.Timestamp(cut)
        trunc = {s: b[b["close_time"] <= cut] for s, b in bars.items()}
        part = strategy.generate(trunc)
        want = [s for s in full if s.time <= cut]
        got = [s for s in part if s.time <= cut]
        if want != got:
            missing = [s for s in want if s not in got][:3]
            extra = [s for s in got if s not in want][:3]
            raise AssertionError(f"look-ahead at cutoff {cut}: missing={missing} extra={extra}")
