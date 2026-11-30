"""Tick-exact backtest simulator (quote-exact on Exness's recorded bid/ask).

Rules (PLAN.md, "Backtest exactness rules"):
- A signal decided at bar close `t` is sent at t + latency; it fills on the first
  tick with ts >= t + latency (buy at ask, sell at bid). No tick within max_wait:
  the signal expires.
- Long positions trigger and exit on bid, shorts on ask.
- Stop-loss = stop-market: fills at the price of the first tick crossing the level
  (gaps fill worse than the stop), minus adverse slippage.
- Take-profit = limit: fills at the TP level when touched, never better.
- Time exits (flat deadline before the 17:00 New York rollover, or Signal.exit_at)
  and risk force-closes are market orders sent at that time + latency.
- Ticks sharing a timestamp are processed in stored (file) order.
- A sent order counts toward position limits from its arrival (as a pending order does
  live) but is never valued before its fill tick.
- Equity is marked to market on every tick while positions are open; the daily loss
  limit and the drawdown kill switch act on that marked-to-market equity.

The event loop only touches ticks while a position is open (plus entry ticks), so
years of data run in seconds and only a few months are ever in memory.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from bot.config import SymbolSpec
from bot.data.store import TickStore, ns
from bot.risk.engine import RiskEngine, RiskState
from bot.sessions import flat_deadline_utc, is_weekday_trading_day, trading_day_of
from bot.strategies.base import Signal

INF = np.iinfo(np.int64).max
SEC = 10**9
# how far past a time exit we look for a tick (covers weekends / holidays / data holes)
EXIT_SEARCH_NS = 4 * 86_400 * SEC


@dataclass
class Position:
    signal: Signal
    symbol: str
    side: int
    volume: float
    entry_ns: int
    entry_price: float
    sl: float
    tp: float | None
    deadline_ns: int
    risk_amount: float
    contract_size: float
    commission: float               # round trip, account currency
    exit_ns: int = INF               # natural exit (SL / TP / time), computed at entry
    exit_price: float = math.nan
    exit_reason: str = ""
    max_gap_s: float = 0.0           # longest quote gap while the position was open

    def pnl_at(self, price: np.ndarray | float):
        """Unrealised P&L at an executable exit price (bid for longs, ask for shorts)."""
        return self.side * (price - self.entry_price) * self.volume * self.contract_size


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    rejections: pd.DataFrame
    equity: pd.DataFrame              # realized equity after each closed trade
    initial_equity: float
    final_equity: float
    max_dd_mtm_pct: float             # max drawdown of marked-to-market equity
    killed: bool
    killed_reason: str
    settings: dict = field(default_factory=dict)
    start: pd.Timestamp | None = None     # backtest period [start, end), for per-day metrics
    end: pd.Timestamp | None = None


class Simulator:
    def __init__(self, stores: dict[str, TickStore], specs: dict[str, SymbolSpec], settings: dict,
                 initial_equity: float = 10_000.0, spread_ref: dict[str, pd.Series] | None = None,
                 seed: int = 0):
        self.stores, self.specs, self.settings = stores, specs, settings
        ex, acct = settings["execution"], settings["account"]
        self.latency_ns = int(ex["latency_ms"] * 1_000_000)
        self.max_wait_ns = int(ex["max_wait_s"] * SEC)
        # no entry if the market had no quote for this long before the order (feed outage)
        self.max_quote_age_ns = int(ex.get("max_quote_age_s", 300) * SEC)
        self.slip_points = float(ex.get("slippage_points", 0))
        self.rand_slip_points = float(ex.get("random_slippage_points", 0))
        self.rng = np.random.default_rng(seed)
        self.commission_side = float(acct.get("commission_per_lot_side", 0.0))
        self.initial_equity = initial_equity
        self.risk = RiskEngine(settings["risk"], acct["currency"], RiskState(peak_equity=initial_equity),
                               self.commission_side)
        # spread reference: per symbol, a Series of typical spread indexed by the time it
        # became known (UTC); looked up strictly before the order time.
        self.spread_ref = {}
        for sym, ser in (spread_ref or {}).items():
            ser = ser.dropna()
            self.spread_ref[sym] = (pd.DatetimeIndex(ser.index).as_unit("ns").asi8, ser.to_numpy(np.float64))
        self.realized = initial_equity
        self.max_dd_mtm = 0.0
        self.open: list[Position] = []
        self.trades: list[dict] = []
        self.rejections: list[dict] = []
        self.equity_points: list[tuple[int, float]] = [(0, initial_equity)]

    # ------------------------------------------------------------------ helpers
    def _slip(self, spec: SymbolSpec) -> float:
        pts = self.slip_points
        if self.rand_slip_points > 0:
            pts += self.rng.uniform(0, self.rand_slip_points)
        return pts * spec.point

    def _spread_ref_at(self, symbol: str, t: int) -> float | None:
        ref = self.spread_ref.get(symbol)
        if ref is None:
            return None
        idx, vals = ref
        i = np.searchsorted(idx, t, "left") - 1   # strictly before t
        return float(vals[i]) if i >= 0 else None

    def _reject(self, sig: Signal, reason: str, t: int | None = None) -> None:
        self.rejections.append({"time": sig.time, "symbol": sig.symbol, "side": sig.side,
                                "tag": sig.tag, "reason": reason,
                                "at": pd.Timestamp(t, tz="UTC") if t else pd.NaT})

    def _first_tick_at_or_after(self, symbol: str, t: int, horizon: int):
        ts, bid, ask = self.stores[symbol].slice(t, t + horizon)
        if len(ts) == 0:
            return None
        return int(ts[0]), float(bid[0]), float(ask[0])

    # ------------------------------------------------------------------ exits
    def _natural_exit(self, p: Position) -> None:
        """First of: SL trigger, TP touch, or time exit (market at deadline + latency)."""
        spec = self.specs[p.symbol]
        time_exit_ns = p.deadline_ns + self.latency_ns
        store = self.stores[p.symbol]
        ts, bid, ask = store.slice(p.entry_ns, time_exit_ns + 3600 * SEC)
        d = int(np.searchsorted(ts, time_exit_ns, "left"))
        if d == len(ts):   # no tick within an hour after the time exit: look further (weekend, hole)
            ts, bid, ask = store.slice(p.entry_ns, time_exit_ns + EXIT_SEARCH_NS)
        d = int(np.searchsorted(ts, time_exit_ns, "left"))
        # index 0 is the entry tick itself (first tick at entry_ns); triggers start after it.
        # The time-exit tick d is checked too: SL/TP orders still rest at the broker when the
        # market close arrives, so a gap through TP there fills at TP, not the better quote
        # (Copilot review 2026-11-28).
        px = bid if p.side == 1 else ask
        window = px[1:d + 1] if d < len(ts) else px[1:d]
        if p.side == 1:
            sl_hit = window <= p.sl
            tp_hit = window >= p.tp if p.tp is not None else None
        else:
            sl_hit = window >= p.sl
            tp_hit = window <= p.tp if p.tp is not None else None
        j_sl = int(np.argmax(sl_hit)) if sl_hit.any() else None
        j_tp = int(np.argmax(tp_hit)) if tp_hit is not None and tp_hit.any() else None
        if j_sl is not None and (j_tp is None or j_sl <= j_tp):   # same tick: SL wins
            k = 1 + j_sl
            p.exit_ns, p.exit_reason = int(ts[k]), "sl"
            p.exit_price = float(px[k]) - p.side * self._slip(spec)
        elif j_tp is not None:
            k = 1 + j_tp
            p.exit_ns, p.exit_reason, p.exit_price = int(ts[k]), "tp", float(p.tp)
        elif d < len(ts):
            p.exit_ns, p.exit_reason = int(ts[d]), "time"
            p.exit_price = float(px[d]) - p.side * self._slip(spec)
        else:
            raise RuntimeError(f"no tick to exit {p.symbol} position after {pd.Timestamp(time_exit_ns, tz='UTC')}")

    def _force_exit(self, p: Position, t: int, reason: str) -> None:
        """Market close sent at t (arrives t + latency) unless SL/TP already got there first."""
        arrive = t + self.latency_ns
        if p.exit_ns <= arrive:
            return
        tick = self._first_tick_at_or_after(p.symbol, arrive, EXIT_SEARCH_NS)
        if tick is None:
            raise RuntimeError(f"no tick to force-close {p.symbol}")
        tts, b, a = tick
        if tts >= p.exit_ns:
            return
        px = b if p.side == 1 else a
        p.exit_ns, p.exit_reason = tts, reason
        p.exit_price = px - p.side * self._slip(self.specs[p.symbol])

    def _close(self, p: Position) -> None:
        # longest quote gap over the ACTUAL holding period (a forced exit may come early)
        ts = self.stores[p.symbol].slice(p.entry_ns, p.exit_ns + 1)[0]
        p.max_gap_s = float(np.diff(ts).max() / SEC) if len(ts) > 1 else 0.0
        pnl = p.pnl_at(p.exit_price) - p.commission
        self.realized += pnl
        self.open.remove(p)
        self.equity_points.append((p.exit_ns, self.realized))
        self.trades.append({
            "symbol": p.symbol, "side": p.side, "tag": p.signal.tag,
            "signal_time": p.signal.time, "entry_time": pd.Timestamp(p.entry_ns, tz="UTC"),
            "entry": p.entry_price, "volume": p.volume, "sl": p.sl, "tp": p.tp,
            "exit_time": pd.Timestamp(p.exit_ns, tz="UTC"), "exit": p.exit_price, "reason": p.exit_reason,
            "commission": p.commission, "pnl": pnl, "risk": p.risk_amount,
            "r": pnl / p.risk_amount if p.risk_amount else math.nan,
            "equity_after": self.realized, "max_gap_s": p.max_gap_s,
        })
        # mark the book to market at the exit tick (a gap stop may be the only tick seen)
        equity = self.realized + sum(self._mark(q, p.exit_ns) for q in self.open)
        self._update_dd(equity)
        kind = self.risk.check_equity(equity)
        if kind:
            for q in list(self.open):
                self._force_exit(q, p.exit_ns, "kill_switch" if kind == "kill" else "daily_limit")

    def _update_dd(self, equity: float) -> None:
        st = self.risk.state
        st.peak_equity = max(st.peak_equity, equity)
        self.max_dd_mtm = max(self.max_dd_mtm, (st.peak_equity - equity) / st.peak_equity)

    # ------------------------------------------------------------------ marked-to-market scan
    def _scan(self, t_from: int, t_to: int) -> tuple[int, str] | None:
        """Mark open positions to market on EVERY tick in [t_from, t_to) (ticks sharing a
        timestamp in stored order; symbols merged stably by time); update the peak and max
        drawdown; return (time, 'kill'|'daily') at the first limit breach."""
        if not self.open or t_to <= t_from:
            return None
        syms = sorted({p.symbol for p in self.open})
        data, ts_l, src_l, loc_l = {}, [], [], []
        for k, sym in enumerate(syms):
            ts, bid, ask = self.stores[sym].slice(t_from, t_to)
            data[sym] = (k, bid, ask, self.stores[sym].last_before(t_from))
            ts_l.append(ts)
            src_l.append(np.full(len(ts), k))
            loc_l.append(np.arange(len(ts)))
        all_ts = np.concatenate(ts_l)
        if len(all_ts) == 0:
            return None
        src, loc = np.concatenate(src_l), np.concatenate(loc_l)
        order = np.lexsort((loc, src, all_ts))           # by time, then symbol, then file order
        times, src, loc = all_ts[order], src[order], loc[order]
        floating = np.zeros(len(times))
        for p in self.open:
            k, bid, ask, prev = data[p.symbol]
            last = np.maximum.accumulate(np.where(src == k, loc, -1))   # this symbol's latest tick
            arr = bid if p.side == 1 else ask
            prev_px = np.nan if prev is None else (prev[1] if p.side == 1 else prev[2])
            px = np.where(last >= 0, arr[np.clip(last, 0, None)] if len(arr) else prev_px, prev_px)
            pnl = p.pnl_at(px) - p.commission / 2       # entry-side commission already paid
            live = (times >= p.entry_ns) & ~np.isnan(px)
            floating += np.where(live, pnl, 0.0)
        equity = self.realized + floating
        peak = np.maximum.accumulate(np.maximum(equity, self.risk.state.peak_equity))
        dd = (peak - equity) / peak
        kill_floor = peak * (1 - self.risk.cfg["max_drawdown_pct"] / 100)
        none = np.zeros(len(times), bool)
        breach_kill = equity <= kill_floor if not self.risk.state.killed else none
        breach_day = equity <= self.risk.daily_floor() if not self.risk.state.day_blocked else none
        hit = breach_kill | breach_day
        end = int(np.argmax(hit)) + 1 if hit.any() else len(times)
        self.max_dd_mtm = max(self.max_dd_mtm, float(dd[:end].max()))
        self.risk.state.peak_equity = float(peak[end - 1])
        if hit.any():
            k = end - 1
            return int(times[k]), ("kill" if breach_kill[k] else "daily")
        return None

    # ------------------------------------------------------------------ entries
    def _try_open(self, sig: Signal) -> None:
        spec = self.specs[sig.symbol]
        order_ns = ns(sig.time) + self.latency_ns
        tday = trading_day_of(pd.Timestamp(order_ns, tz="UTC"))
        self.risk.new_day(tday.isoformat(), self.realized + 0.0)
        if self.risk.state.killed:
            return self._reject(sig, "killed", order_ns)
        if not is_weekday_trading_day(tday):
            return self._reject(sig, "not_a_trading_day", order_ns)
        rcfg = self.risk.cfg
        deadline = ns(flat_deadline_utc(tday, rcfg["flat_buffer_min"], rcfg["friday_flat_buffer_min"]))
        if sig.exit_at is not None:
            deadline = min(deadline, ns(sig.exit_at))
        if order_ns >= deadline:
            return self._reject(sig, "past_flat_deadline", order_ns)
        tick = self._first_tick_at_or_after(sig.symbol, order_ns, self.max_wait_ns)
        if tick is None:
            return self._reject(sig, "no_tick_within_max_wait", order_ns)
        t_e, bid_e, ask_e = tick
        if t_e >= deadline:
            return self._reject(sig, "past_flat_deadline", t_e)
        n_sym = sum(p.symbol == sig.symbol for p in self.open)
        reason = self.risk.check_entry(n_sym, len(self.open), ask_e - bid_e, self._spread_ref_at(sig.symbol, order_ns))
        if reason:
            return self._reject(sig, reason, t_e)
        prev = self.stores[sig.symbol].last_before(order_ns)
        if prev is None or order_ns - prev[0] > self.max_quote_age_ns:
            return self._reject(sig, "stale_quotes", t_e)       # feed outage before the order
        entry = (ask_e if sig.side == 1 else bid_e) + sig.side * self._slip(spec)
        sl = round(sig.stop_loss, spec.digits)
        # broker rejects stops on the wrong side of the market ("invalid stops")
        if (sig.side == 1 and sl >= bid_e) or (sig.side == -1 and sl <= ask_e):
            return self._reject(sig, "invalid_stops", t_e)
        if sig.tp_r is not None:
            tp = round(entry + sig.side * sig.tp_r * abs(entry - sl), spec.digits)
        else:
            tp = round(sig.take_profit, spec.digits) if sig.take_profit is not None else None
        if tp is not None and ((sig.side == 1 and tp <= bid_e) or (sig.side == -1 and tp >= ask_e)):
            return self._reject(sig, "invalid_stops", t_e)
        equity_now = self.realized + sum(self._mark(p, t_e) for p in self.open)
        open_notional = sum(p.volume * p.contract_size * p.entry_price for p in self.open)
        worst_slip = (self.slip_points + self.rand_slip_points) * spec.point
        size = self.risk.size(spec, entry, sl, equity_now, open_notional, worst_slip)
        if size.volume == 0:
            return self._reject(sig, size.reason, t_e)
        p = Position(sig, sig.symbol, sig.side, size.volume, t_e, entry, sl, tp, deadline,
                     size.risk_amount, spec.contract_size, 2 * self.commission_side * size.volume)
        self._natural_exit(p)
        self.open.append(p)
        self.risk.state.trades_today += 1

    def _mark(self, p: Position, t: int) -> float:
        """Unrealised P&L at time t (0 before the position's fill tick)."""
        if t < p.entry_ns:
            return 0.0
        last = self.stores[p.symbol].last_before(t + 1)
        if last is None:
            return 0.0
        return float(p.pnl_at(last[1] if p.side == 1 else last[2])) - p.commission / 2

    # ------------------------------------------------------------------ main loop
    def run(self, signals: list[Signal], start=None, end=None) -> BacktestResult:
        """Simulate `signals`. start/end (UTC) define the period used for per-day metrics;
        they default to the first signal and the last exit."""
        sigs = sorted(signals, key=lambda s: (ns(s.time), s.symbol))
        self.period = (pd.Timestamp(start) if start is not None else None,
                       pd.Timestamp(end) if end is not None else None)
        i, t = 0, (ns(sigs[0].time) if sigs else 0)
        while True:
            next_entry = ns(sigs[i].time) + self.latency_ns if i < len(sigs) else INF
            next_exit = min((p.exit_ns for p in self.open), default=INF)
            t_next = min(next_entry, next_exit)
            if t_next == INF:
                break
            breach = self._scan(t, t_next)
            if breach is not None:
                tb, kind = breach
                for p in list(self.open):
                    self._force_exit(p, tb, "kill_switch" if kind == "kill" else "daily_limit")
                if kind == "kill":
                    self.risk.state.killed = True
                    self.risk.state.killed_reason = f"drawdown limit hit at {pd.Timestamp(tb, tz='UTC')}"
                else:
                    self.risk.state.day_blocked = True
                t = tb
                continue
            if next_exit <= next_entry:
                p = min(self.open, key=lambda q: q.exit_ns)
                self._close(p)
                t = p.exit_ns
            else:
                self._try_open(sigs[i])
                i += 1
                t = next_entry
        return self._result()

    def _result(self) -> BacktestResult:
        trades = pd.DataFrame(self.trades)
        rej = pd.DataFrame(self.rejections, columns=["time", "symbol", "side", "tag", "reason", "at"])
        eq = pd.DataFrame(self.equity_points[1:], columns=["t", "equity"])
        if len(eq):
            eq["t"] = pd.to_datetime(eq["t"], utc=True)
        start, end = getattr(self, "period", (None, None))
        if start is None and len(trades):
            start = trades["signal_time"].min()
        if end is None and len(trades):
            end = trades["exit_time"].max()
        return BacktestResult(trades, rej, eq, self.initial_equity, self.realized, 100 * self.max_dd_mtm,
                              self.risk.state.killed, self.risk.state.killed_reason, self.settings,
                              start, end)
