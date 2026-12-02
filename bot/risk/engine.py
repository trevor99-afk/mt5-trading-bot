"""Risk engine: sizing and hard limits. Shared by the simulator and the live executor.

Strategies cannot bypass it: every order goes through `check_entry` and `size`, and
equity is checked against the daily loss limit and the drawdown kill switch.
The kill switch is persisted (see RiskState.save/load) and only a human resets it.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from bot.config import RISK_PER_TRADE_HARD_CAP_PCT, SymbolSpec
from bot.files import RETRY_S, replace_file


@dataclass
class RiskState:
    peak_equity: float
    day: str | None = None
    day_start_equity: float = 0.0
    trades_today: int = 0
    day_blocked: bool = False
    killed: bool = False
    killed_reason: str = ""

    def save(self, path: Path, retry_s: float = RETRY_S) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2))
        replace_file(tmp, path, retry_s)

    @classmethod
    def load(cls, path: Path) -> "RiskState":
        return cls(**json.loads(Path(path).read_text()))


@dataclass(frozen=True)
class SizeResult:
    volume: float
    risk_amount: float      # account currency lost if the stop fills exactly at its level
    reason: str = ""        # non-empty when volume == 0


class RiskEngine:
    def __init__(self, risk_cfg: dict, account_currency: str, state: RiskState,
                 commission_per_lot_side: float = 0.0):
        self.cfg = risk_cfg
        self.account_currency = account_currency
        self.state = state
        self.commission_per_lot_side = commission_per_lot_side
        pct = risk_cfg["risk_per_trade_pct"]
        if not 0 < pct <= RISK_PER_TRADE_HARD_CAP_PCT:
            raise ValueError(f"risk_per_trade_pct {pct} outside (0, {RISK_PER_TRADE_HARD_CAP_PCT}]")

    # ------------------------------------------------------------------ currency
    def to_account(self, amount: float, currency: str) -> float:
        if currency != self.account_currency:
            # Needs contemporaneous conversion quotes; not implemented yet (PLAN.md).
            raise NotImplementedError(f"{currency} -> {self.account_currency} conversion not implemented")
        return amount

    # ------------------------------------------------------------------ days / equity
    def new_day(self, day: str, equity: float) -> None:
        s = self.state
        if s.day != day:
            s.day, s.day_start_equity, s.trades_today, s.day_blocked = day, equity, 0, False

    def daily_floor(self) -> float:
        return self.state.day_start_equity * (1 - self.cfg["daily_loss_limit_pct"] / 100)

    def kill_floor(self, peak: float | None = None) -> float:
        return (self.state.peak_equity if peak is None else peak) * (1 - self.cfg["max_drawdown_pct"] / 100)

    def check_equity(self, equity: float) -> str:
        """Update peak; return 'kill', 'daily' or '' and set the matching flags."""
        s = self.state
        s.peak_equity = max(s.peak_equity, equity)
        if not s.killed and equity <= self.kill_floor():
            s.killed, s.killed_reason = True, f"drawdown: equity {equity:.2f} <= {self.kill_floor():.2f}"
            return "kill"
        if not s.day_blocked and equity <= self.daily_floor():
            s.day_blocked = True
            return "daily"
        return ""

    # ------------------------------------------------------------------ entry checks
    def check_entry(self, n_open_symbol: int, n_open_total: int,
                    spread_now: float | None = None, spread_ref: float | None = None) -> str:
        s, c = self.state, self.cfg
        if s.killed:
            return "killed"
        if s.day_blocked:
            return "daily_limit"
        if s.trades_today >= c["max_trades_per_day"]:
            return "max_trades_per_day"
        if n_open_symbol >= c["max_open_per_symbol"]:
            return "max_open_per_symbol"
        if n_open_total >= c["max_open_total"]:
            return "max_open_total"
        if spread_now is not None and spread_ref is not None and spread_ref > 0:
            if spread_now > c["spread_filter_mult"] * spread_ref:
                return "spread"
        return ""

    def size(self, spec: SymbolSpec, entry_price: float, stop_loss: float, equity: float,
             open_notional: float = 0.0, exit_slippage_price: float = 0.0) -> SizeResult:
        """Volume (lots) so that a stop at its level loses <= risk_per_trade_pct of equity.

        Loss per lot = |entry - SL| (+ expected exit slippage) x contract size + round-trip
        commission. Rounded DOWN to the lot step; then capped by volume_max and by the
        effective leverage limit (aggregate notional across open positions).
        """
        dist = abs(entry_price - stop_loss) + exit_slippage_price
        if dist <= 0:
            return SizeResult(0.0, 0.0, "zero_stop_distance")
        budget = equity * self.cfg["risk_per_trade_pct"] / 100
        loss_per_lot = self.to_account(dist * spec.contract_size, spec.profit_currency) \
            + 2 * self.commission_per_lot_side
        notional_per_lot = self.to_account(entry_price * spec.contract_size, spec.profit_currency)
        lots = budget / loss_per_lot
        lev_room = self.cfg["max_leverage"] * equity - open_notional
        lots = min(lots, spec.volume_max, max(lev_room, 0.0) / notional_per_lot)
        steps = math.floor(lots / spec.volume_step + 1e-9)
        volume = round(steps * spec.volume_step, 8)
        if volume < spec.volume_min:
            return SizeResult(0.0, 0.0, "volume_below_min")
        return SizeResult(volume, volume * loss_per_lot)
