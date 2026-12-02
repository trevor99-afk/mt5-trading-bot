r"""1-second scalper (Exness DEMO only): tick momentum in, held about 1 second, then closed.

    .venv\Scripts\python.exe -m bot.live.scalper --dry-run       # paper: live quotes, sends nothing
    .venv\Scripts\python.exe -m bot.live.scalper                 # trade on the Exness demo account
    .venv\Scripts\python.exe -m bot.live.scalper --minutes 30    # stop by itself after 30 minutes

Owner's request (2026-11-28): an auto-trader whose trades last about one second. Once per
decision_every_s it reads the latest quote from BridgeEA; when the mid has moved at least
k_spread x spread over the last lookback_s it sends a market order through ExecutorEA (mode
"momentum": with the move, "fade": against it), holds it hold_s and closes it. Settings: the
[scalper] section of config/settings.toml.

Honest expectation: a 1-second trade must win back the whole spread (gold on Standard: ~0.16 USD
per oz, i.e. ~$0.16 per 0.01 lot) within one second. reports/study_1s_trades.txt shows what this
rule did on recorded Exness ticks.

Safety, on top of ExecutorEA's own (demo only, mandatory stop-loss, symbol whitelist, max lots and
positions, closes every position at its deadline even if Python is gone):
- refuses to run unless MT5 reports a DEMO account; re-checked every check_every_s;
- every order has a broker-side stop-loss (sl_spread_mult x spread) and an EA deadline of
  hold_s + deadline_grace_s after the decision (EA deadlines have 1 s resolution and are checked
  every ExecutorEA InpPollMs, so MT5 closes it about 2-3 s after entry if this process dies);
- the same RiskEngine as the other traders, with its own state in state/scalper/: risk per trade
  caps the volume, daily loss limit, kill switch (persisted, manual reset; both close only the
  scalper's own positions, never the gold trader's), max trades per day,
  spread filter; no entries on stale quotes, during warm-up, outside broker sessions, near the
  17:00 New York rollover or at weekends;
- one scalper trade at a time; a close that keeps failing, or any failed open, stops
  new entries until MT5 shows no scalper position; stray scalper positions are closed.
For tighter holds set InpPollMs = 50 on ExecutorEA and BridgeEA (default 200 ms).
Log: state/scalper/scalper_log.jsonl (dry run: state/scalper/dry-run/).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import uuid
from dataclasses import asdict
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from bot.config import SymbolSpec, load_settings  # noqa: E402
from bot.files import BLOCKED, blocked_reason, mark_blocked  # noqa: E402
from bot.live.open_ledger import OpenLedger  # noqa: E402
from bot.live.trader import (DAY_KEYS, MAGIC, ExecClient, in_trade_session, now_utc, open_request,  # noqa: E402
                             try_lock, unlock)
from bot.mt5_bridge import BridgeError, MT5Bridge  # noqa: E402
from bot.risk.engine import RiskEngine, RiskState  # noqa: E402
from bot.sessions import flat_deadline_utc, is_weekday_trading_day, rollover_utc, trading_day_of  # noqa: E402
from bot.strategies.scalp import MODES, Quote, QuoteBuffer, tick_signal  # noqa: E402
from bot.validation.approval import approved  # noqa: E402

STATE_DIR = ROOT / "state" / "scalper"
DEMO = "ACCOUNT_TRADE_MODE_DEMO"
# Scalper ids start with "s"; trader ids are sha256 hex (0-9a-f), so ExecutorEA's position
# comment "b:s<...>:<deadline>" tells scalper positions apart from the other trader's.
ID_PREFIX = "s"
CLOSED_AT = re.compile(r"closed at\s+([0-9.]+)")
MAX_HOLD_S = 60
ALERT_EVENTS = {"start", "stop", "kill_switch", "daily_limit", "error", "halted"}


def new_id() -> str:
    return ID_PREFIX + uuid.uuid4().hex[:15]


@dataclass
class OpenTrade:
    sid: str
    ticket: int
    side: int
    volume: float
    entry: float          # fill price (dry run: the quote at the decision)
    sl: float
    opened: float         # monotonic seconds of the fill (estimated: see decide())
    close_at: float       # monotonic seconds when the close is due
    failures: int = 0
    confirmed: bool = False   # position ticket looked up by its comment (Codex review)
    seen: bool = False        # MT5 showed this position at least once
    exit_price: float | None = None   # from the answer that reported the close
    deadline: float = 0.0     # monotonic time of ExecutorEA's deadline for it


def price(x) -> float | None:
    """A real price, or None (0, NaN, text and missing values are not prices)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v > 0 else None


class Scalper:
    def __init__(self, settings: dict, bridge: MT5Bridge, execu: ExecClient, symbol: str | None = None,
                 state_dir: Path = STATE_DIR, dry_run: bool = False, alert=None, clock=now_utc,
                 mono=time.monotonic, overrides: dict | None = None):
        self.cfg = cfg = {**settings["scalper"], **(overrides or {})}
        if cfg["mode"] not in MODES:
            raise ValueError(f"scalper mode must be one of {MODES}")
        if not 0 < cfg["hold_s"] <= MAX_HOLD_S:
            raise ValueError(f"hold_s must be in (0, {MAX_HOLD_S}]")
        self.symbol = symbol or cfg["symbol"]
        self.bridge, self.exec, self.dry_run, self.alert = bridge, execu, dry_run, alert
        self.clock, self.mono = clock, mono
        self.state_dir = Path(state_dir) / ("dry-run" if dry_run else "")
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.risk_path = self.state_dir / "risk.json"
        self._saved: dict | None = None
        self.log_path = self.state_dir / "scalper_log.jsonl"
        self._lock = open(self.state_dir / "scalper.lock", "a+")
        if not try_lock(self._lock):
            self._lock.close()
            raise SystemExit("another scalper is already running on this state directory")
        acct = bridge.account()
        if acct.get("trade_mode") != DEMO:
            self.close()
            raise SystemExit(f"REFUSING TO TRADE: MT5 account is {acct.get('trade_mode')}, not DEMO")
        if acct.get("currency") != settings["account"]["currency"]:
            self.close()
            raise SystemExit(f"account currency {acct.get('currency')} != settings {settings['account']['currency']}")
        self.equity = float(acct["equity"])
        risk_cfg = {**settings["risk"], "max_trades_per_day": cfg["max_trades_per_day"], "max_open_per_symbol": 1}
        state = RiskState.load(self.risk_path) if self.risk_path.exists() else RiskState(peak_equity=self.equity)
        if blocked_reason(self.state_dir):
            state.killed, state.killed_reason = True, blocked_reason(self.state_dir)
        self.risk = RiskEngine(risk_cfg, acct["currency"], state, settings["account"]["commission_per_lot_side"])
        s = bridge.spec(self.symbol)
        self.spec = SymbolSpec(self.symbol, float(s["contract_size"]), int(s["digits"]), float(s["point"]),
                               float(s["volume_min"]), float(s["volume_step"]), float(s["volume_max"]),
                               s["profit_currency"], s["margin_currency"], True, s.get("description", ""))
        self.stops_level = float(s.get("stops_level_points", 0) or 0) * self.spec.point
        self.sessions = s.get("trade_sessions_server_time")
        # crypto (BTCUSDm) trades 24/7 at Exness: no weekend / rollover pauses for such symbols
        self.always_open = bool(self.sessions) and all(self.sessions.get(d) == [["00:00", "24:00"]] for d in DAY_KEYS)
        self.contracts = {self.symbol: self.spec.contract_size}
        self.offset_min = int(bridge.ping().get("server_gmt_offset_minutes", 0))
        self.buf = QuoteBuffer(keep_s=3600.0)
        self.last_new_tick: float | None = None       # monotonic time the newest tick was first seen
        self.trade: OpenTrade | None = None
        self.halted = ""                              # non-empty: new entries stopped (see check())
        self.halt_until = 0.0                         # ... and not lifted before this monotonic time
        # The halt after an unclear open lives in memory only, so a (re)start waits out the longest EA
        # deadline an earlier process could have left behind (it may have used a longer --hold), then
        # check() must see MT5 flat (Copilot; Codex). The 300 s warm-up is longer anyway.
        self.halted = "startup: an earlier process may have left an open order"
        self.halt_until = self.mono() + cfg["order_expiry_s"] + 1 + MAX_HOLD_S + cfg["deadline_grace_s"] + 2
        self.n_open_symbol = self.n_open_total = 0
        self.open_notional = 0.0
        self.next_check = self.next_decision = self.cooldown_until = 0.0
        self.next_status = self.mono() + 60.0
        self.skips: Counter = Counter()
        self.stats = {"trades": 0, "wins": 0, "pnl_usd": 0.0, "unknown_exit": 0}
        self.log("start", dry_run=dry_run, symbol=self.symbol, equity=self.equity, server=acct.get("server"),
                 killed=state.killed, always_open=self.always_open, **{k: cfg[k] for k in ("hold_s", "mode", "lookback_s", "k_spread", "volume")})

    # ------------------------------------------------------------------ utils
    def log(self, event: str, **data) -> None:
        rec = {"utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "event": event, **data}
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        print(json.dumps(rec, default=str), flush=True)
        if self.alert and event in ALERT_EVENTS:
            try:
                self.alert(f"[scalper DEMO{' dry-run' if self.dry_run else ''}] {event}: "
                           + json.dumps(data, default=str)[:900])
            except Exception:
                pass

    def describe(self) -> dict:
        """The exact configuration, for the validation gate."""
        return {"name": "scalp_1s", "symbol": self.symbol, **{k: v for k, v in sorted(self.cfg.items()) if k != "symbol"}}

    def save(self, retry_s: float = 1.0) -> None:
        """Write the risk state if it changed (check() runs every second; each write can meet a virus scan)."""
        now = asdict(self.risk.state)
        if now == self._saved and self.risk_path.exists():
            return
        self._saved = None                                 # a failed write must be tried again
        self.risk.state.save(self.risk_path, retry_s=retry_s)
        self._saved = now

    def close(self) -> None:
        if not self._lock.closed:
            unlock(self._lock)
            self._lock.close()

    def _contract(self, sym: str) -> float:
        if sym not in self.contracts:
            self.contracts[sym] = float(self.bridge.spec(sym)["contract_size"])
        return self.contracts[sym]

    # ------------------------------------------------------------------ data
    def poll(self) -> Quote | None:
        q = self.bridge.quote(self.symbol)
        off = int(q.get("server_gmt_offset_minutes", self.offset_min))
        quote = Quote(int(q["time_msc"]) / 1000.0 - off * 60, float(q["bid"]), float(q["ask"]))
        if self.buf.add(quote):
            self.last_new_tick = self.mono()
        return self.buf.last()

    def tick_age(self) -> float:
        """Seconds since the newest tick first appeared (local monotonic clock, so a PC clock
        that is off by a few seconds cannot make stale quotes look fresh)."""
        return math.inf if self.last_new_tick is None else self.mono() - self.last_new_tick

    # ------------------------------------------------------------------ periodic checks
    def refresh_account(self) -> str:
        """Fresh equity -> daily limit / kill switch ('kill', 'daily' or ''). Either one closes the
        scalper's own positions; never ExecutorEA's closeall, which would also close the gold trader's
        (same magic number; lead session's review)."""
        acct = self.bridge.account()
        if acct.get("trade_mode") != DEMO:
            raise SystemExit("account is no longer DEMO: stopping")
        self.equity = equity = float(acct["equity"])
        self.risk.new_day(trading_day_of(self.clock()).isoformat(), equity)
        kind = self.risk.check_equity(equity)
        failed = None
        try:
            self.save(0.2 if kind else 1.0)            # a tripped limit is on disk before anything can fail
        except OSError as e:
            if not kind:
                raise
            failed = e
            mark_blocked(self.state_dir, f"{kind} limit at equity {equity} could not be saved: {e}")
        if kind:
            self.log("kill_switch" if kind == "kill" else "daily_limit", equity=equity,
                     peak=self.risk.state.peak_equity, day_start=self.risk.state.day_start_equity)
            if not self.dry_run:
                self._close_positions(self.my_positions(), "kill switch" if kind == "kill" else "daily loss limit")
        if failed is not None:
            raise failed
        return kind

    def my_positions(self) -> list[dict]:
        return [p for p in self.bridge.positions()["positions"]
                if int(p.get("magic", 0)) == MAGIC and str(p.get("comment", "")).startswith("b:" + ID_PREFIX)]

    def check(self) -> None:
        """Account, risk limits and position reconciliation (every check_every_s while flat)."""
        kind = self.refresh_account()
        equity = self.equity
        pos = [p for p in self.bridge.positions()["positions"] if int(p.get("magic", 0)) == MAGIC]
        pos += [{**o, "pending": True} for o in self.bridge.orders()["orders"] if int(o.get("magic", 0)) == MAGIC]
        mine = [p for p in pos if str(p.get("comment", "")).startswith("b:" + ID_PREFIX)]
        self.n_open_symbol = sum(p.get("symbol") == self.symbol for p in pos)
        self.n_open_total = len(pos)
        self.open_notional = sum(float(p.get("volume", 0) or 0) * self._contract(p["symbol"])
                                 * float(p.get("price_open", 0) or 0) for p in pos)
        if not kind and mine and self.trade is None and not self.dry_run:
            self._close_positions(mine, "stray scalper position")
        if self.halted and not mine and self.mono() >= self.halt_until:
            self.log("resumed", was=self.halted)
            self.halted = ""
        self.save()
        if self.mono() >= self.next_status:
            self.next_status = self.mono() + 60.0
            self.log("status", equity=equity, **self.stats, skips=dict(self.skips), halted=self.halted,
                     trades_today=self.risk.state.trades_today)
            self.skips.clear()

    def _close_positions(self, positions: list[dict], reason: str) -> None:
        for p in positions:
            if p.get("pending"):
                continue                               # ExecutorEA cancels stale bot orders itself
            res = self.exec.send("close", new_id(), int(p["ticket"]))
            self.log("close_position", reason=reason, ticket=p.get("ticket"), result=res)

    # ------------------------------------------------------------------ one cycle
    def step(self) -> None:
        tr = self.trade
        if tr is not None:
            if self.mono() >= tr.close_at:             # the close comes first, nothing may delay it
                self.close_trade()
            elif not tr.confirmed and not self.dry_run:
                self._confirm_ticket(tr)               # the hold is spent waiting anyway
            elif self.mono() >= self.next_check and (tr.failures or tr.close_at - self.mono() > 1.0):
                self.next_check = self.mono() + self.cfg["check_every_s"]
                with self._bridge_timeout(1.0):
                    self.check()                       # keep risk checks running on retries / long holds
            return
        if self.mono() >= self.next_check:
            self.check()
            self.next_check = self.mono() + self.cfg["check_every_s"]
        self.poll()
        if self.mono() >= self.next_decision:
            self.next_decision = self.mono() + self.cfg["decision_every_s"]
            reason = self.decide()
            if reason:
                self.skips[reason] += 1

    def gate(self) -> str:
        """Reasons not to look for an entry right now ('' = free to trade)."""
        if self.halted:
            return "halted"
        if self.risk.state.killed:
            return "killed"
        if self.risk.state.day_blocked:
            return "daily_limit"
        if self.mono() < self.cooldown_until:
            return "cooldown"
        now, rc, c = self.clock(), self.risk.cfg, self.cfg
        if not self.always_open:
            tday = trading_day_of(now)
            if not is_weekday_trading_day(tday):
                return "weekend"
            flat = flat_deadline_utc(tday, rc["flat_buffer_min"], rc["friday_flat_buffer_min"])
            if now + pd.Timedelta(seconds=c["hold_s"] + c["deadline_grace_s"] + 60) >= flat:
                return "near_rollover"
            if now < rollover_utc(tday - timedelta(days=1)) + pd.Timedelta(minutes=c["after_rollover_min"]):
                return "after_rollover"
            server_now = now.tz_convert("UTC").tz_localize(None) + pd.Timedelta(minutes=self.offset_min)
            if not in_trade_session(self.sessions, server_now):
                return "market_closed"
        if self.tick_age() > c["max_quote_age_s"]:
            return "stale_quote"
        if self.buf.span_s() < c["warmup_s"]:
            return "warmup"
        return ""

    def decide(self) -> str:
        """Look for an entry; returns '' when a trade was opened, else the reason it was not."""
        reason = self.gate()
        if reason:
            return reason
        c, last = self.cfg, self.buf.last()
        now_t = last.t + self.tick_age()               # "now" on the server's tick clock
        side = tick_signal(self.buf, now_t, c["lookback_s"], c["k_spread"], c["mode"])
        if side == 0:
            return "no_signal"
        bid, ask, spread = last.bid, last.ask, last.spread
        base = {"symbol": self.symbol, "side": side, "bid": bid, "ask": ask}
        self.refresh_account()                         # fresh equity right before the order (Copilot review)
        last = self.poll()                             # ... and a fresh price: that request took a while
        if self.tick_age() > c["max_quote_age_s"]:
            return self._reject(base, "stale_quote")
        if tick_signal(self.buf, last.t + self.tick_age(), c["lookback_s"], c["k_spread"], c["mode"]) != side:
            return self._reject(base, "signal_gone")
        bid, ask, spread = last.bid, last.ask, last.spread
        base = {"symbol": self.symbol, "side": side, "bid": bid, "ask": ask}
        reason = self.risk.check_entry(self.n_open_symbol, self.n_open_total, spread, self.buf.median_spread())
        if reason:
            return self._reject(base, reason)
        d, pt = self.spec.digits, self.spec.point
        dist = max(c["sl_spread_mult"] * spread, spread + self.stops_level + 2 * pt)
        entry = ask if side == 1 else bid
        sl = round(entry - side * dist, d)
        size = self.risk.size(self.spec, entry, sl, self.equity, self.open_notional)
        if size.volume == 0:
            return self._reject(base, size.reason)
        step = self.spec.volume_step
        volume = round(math.floor(min(c["volume"], size.volume) / step + 1e-9) * step, 8)
        if volume < self.spec.volume_min:
            return self._reject(base, "volume_below_min")
        sid = new_id()
        order = {**base, "signal_id": sid, "volume": volume, "entry_quote": entry, "sl": sl,
                 "risk_usd": round(volume * abs(entry - sl) * self.spec.contract_size, 2)}
        if self.dry_run:                               # paper state lives in its own dry-run/ folder
            self.risk.state.trades_today += 1
            self.save()
            self.trade = OpenTrade(sid, 0, side, volume, entry, sl, self.mono(), self.mono() + c["hold_s"])
            self.log("paper_open", **order)
            return ""
        now_s = self.clock().timestamp()
        expiry = int(now_s) + int(c["order_expiry_s"])
        # ExecutorEA accepts the open while TimeGMT() <= expiry (whole seconds), so the latest fill is
        # just before expiry + 1; the deadline counts from there, so even a late fill gets hold_s
        # (Codex follow-up review). If this process dies, MT5 closes it within ~4 s of entry.
        deadline = expiry + 1 + int(math.ceil(c["hold_s"])) + int(c["deadline_grace_s"])
        self.risk.state.trades_today += 1              # counted when sent: an unanswered open may still fill
        self.save()
        sent = self.mono()
        res = self.exec.send(*open_request(sid, self.symbol, side, volume, sl, 0.0, expiry, deadline, self.spec))
        fill = price(res.get("fill_price"))
        if not res.get("ok") or res.get("placed_only") or fill is None:
            # "placed" is accepted, not filled: it may fill later or never. Same rule as a lost answer.
            self.log("open_failed", **order, retcode=res.get("retcode"), error=res.get("error")
                     or ("order placed, not filled" if res.get("placed_only") else "answer without a fill price"))
            self.cooldown_until = self.mono() + c["cooldown_s"]
            # No answer proves that nothing traded: a timeout may hide a fill, and a second ExecutorEA can
            # overwrite a fill's answer with any rejection. Never refund; verify in MT5 before going on.
            self.halted = f"open {sid}: outcome unknown"
            self.halt_until = self.mono() + (deadline - now_s) + 2
            self.log("halted", reason=self.halted, note="no entries until MT5 shows no scalper position "
                     "after the EA deadline; a late fill is closed as a stray position")
            return "open_failed"
        # the broker filled it about half of OrderSend's round trip before ExecutorEA could answer
        now_m, lag = self.mono(), price(res.get("send_ms")) or 0.0
        opened = max(sent, now_m - lag / 2000)
        self.trade = OpenTrade(sid, int(res.get("order") or 0), side, float(res.get("volume") or volume), fill, sl,
                               opened, opened + c["hold_s"], deadline=now_m + deadline - self.clock().timestamp())
        self.log("open", **order, ticket=self.trade.ticket, fill_price=fill, deadline_utc=deadline,
                 slippage_points=round(side * (fill - entry) / pt, 1), send_ms=res.get("send_ms"))
        return ""

    def _find_position(self, sid: str) -> dict | None:
        """None means MT5 answered and has no such position. A failed lookup raises BridgeError: it
        proves nothing about the position (Codex third review)."""
        for p in self.bridge.positions()["positions"]:
            if str(p.get("comment", "")).startswith(f"b:{sid}:"):
                return p
        return None

    def _confirm_ticket(self, tr: OpenTrade) -> None:
        """ExecutorEA answers with the order ticket; find the position's own ticket by its comment
        "b:<id>:<deadline>" (usually equal, but MT5 does not promise it). Retried on every step of
        the hold until found; given up shortly before the close is due (Codex follow-up review)."""
        left = tr.close_at - self.mono()
        if left <= 0.3:
            tr.confirmed = True                        # close with the order ticket; see close_trade()
            return
        try:
            with self._bridge_timeout(left - 0.1):
                p = self._find_position(tr.sid)
        except BridgeError as e:
            self.log("error", error=f"position lookup for {tr.sid} failed: {e}")
            return                                     # retried on the next step of the hold
        if p is not None:
            tr.confirmed = tr.seen = True
            if int(p["ticket"]) != tr.ticket:
                self.log("ticket_corrected", signal_id=tr.sid, order=tr.ticket, position=int(p["ticket"]))
                tr.ticket = int(p["ticket"])

    @contextmanager
    def _bridge_timeout(self, seconds: float):
        """Cap BridgeEA requests while a trade is open: a hanging BridgeEA must not delay the close."""
        old = getattr(self.bridge, "timeout", None)
        if old is not None:
            self.bridge.timeout = min(old, seconds)
        try:
            yield
        finally:
            if old is not None:
                self.bridge.timeout = old

    def _reject(self, base: dict, reason: str) -> str:
        self.log("signal_rejected", **base, reason=reason)
        return reason

    # ------------------------------------------------------------------ closing
    def close_trade(self) -> None:
        tr = self.trade
        if self.dry_run:
            q = self.poll()
            self._finish(tr, q.bid if tr.side == 1 else q.ask, "paper_close")
            return
        res = self.exec.send("close", new_id(), tr.ticket)
        error = str(res.get("error", ""))
        if res.get("ok"):
            m = CLOSED_AT.search(str(res.get("result", "")))
            tr.exit_price = (price(m.group(1)) if m else None) or tr.exit_price
            self._verify_closed(tr, "close reported", reported=True)
        elif "no such position" in error:              # wrong ticket, or the stop-loss / EA deadline came first
            self._verify_closed(tr, error, reported=tr.exit_price is not None)
        else:
            self._close_failed(tr, error)

    def _verify_closed(self, tr: OpenTrade, what: str, reported: bool) -> None:
        """A trade is over only when MT5 no longer shows its position."""
        p = None
        for _ in range(3):                             # MT5's list may lag behind the close by a moment
            try:
                with self._bridge_timeout(1.0):
                    p = self._find_position(tr.sid)
            except BridgeError as e:
                return self._close_failed(tr, f"{what}; position lookup failed: {e}")
            if p is None:
                break
            tr.seen = True
            if int(p["ticket"]) != tr.ticket:
                self.log("ticket_corrected", signal_id=tr.sid, order=tr.ticket, position=int(p["ticket"]))
                tr.ticket = int(p["ticket"])
                tr.close_at = self.mono()              # close it on the next step
                return
        if p is not None:
            self._close_failed(tr, f"{what}, but the position is still open")
        elif reported:
            self._finish(tr, tr.exit_price, "close")
        elif tr.seen:
            self._finish(tr, None, "closed_by_mt5")
        else:                                          # never seen: it may still appear, so this proves nothing
            self._finish(tr, None, "unverified")
            self.halted = f"trade {tr.sid} was never visible in MT5"
            self.halt_until = max(self.halt_until, tr.deadline + 2)
            self.log("halted", reason=self.halted, note="no entries until MT5 shows no scalper position after its deadline")

    def _close_failed(self, tr: OpenTrade, error: str) -> None:
        tr.failures += 1
        self.log("close_failed", signal_id=tr.sid, ticket=tr.ticket, attempt=tr.failures, error=error)
        if tr.failures >= self.cfg["max_close_attempts"]:
            self.halted = f"close of ticket {tr.ticket} failed {tr.failures} times"
            self.halt_until = max(self.halt_until, tr.deadline + 2)
            self.log("halted", reason=self.halted, note="ExecutorEA closes it at its deadline; "
                     "no new entries until MT5 shows it gone")
            self.trade = None
        else:
            tr.close_at = self.mono() + 0.5

    def _finish(self, tr: OpenTrade, exit_price: float | None, event: str) -> None:
        held_ms = round((self.mono() - tr.opened) * 1000)
        pnl = None
        if exit_price is not None:
            pnl = round(tr.side * (exit_price - tr.entry) * self.spec.contract_size * tr.volume, 2)
            self.stats["pnl_usd"] = round(self.stats["pnl_usd"] + pnl, 2)
            self.stats["wins"] += pnl > 0
        else:
            self.stats["unknown_exit"] += 1
        self.stats["trades"] += 1
        self.log(event, signal_id=tr.sid, ticket=tr.ticket, side=tr.side, volume=tr.volume, entry=tr.entry,
                 exit=exit_price, held_ms=held_ms, pnl_usd=pnl, session_pnl_usd=self.stats["pnl_usd"],
                 session_trades=self.stats["trades"])
        self.trade = None
        self.cooldown_until = self.mono() + self.cfg["cooldown_s"]

    # ------------------------------------------------------------------ loop
    def run(self, minutes: float | None = None, sleep=time.sleep) -> int:
        end = self.mono() + minutes * 60 if minutes else math.inf
        code, reason = 0, "time up" if minutes else "stopped"
        try:
            while self.mono() < end or self.trade is not None:
                try:
                    self.step()
                except BridgeError as e:
                    self.log("error", error=str(e))
                    sleep(5.0 if self.trade is None else self.cfg["poll_s"])
                    continue
                if self.risk.state.killed:
                    code, reason = 3, "kill switch tripped; run --reset-kill-switch after review"
                    break
                if self.trade is not None and (self.trade.confirmed or self.dry_run):
                    sleep(min(1.0, max(0.0, self.trade.close_at - self.mono())))
                else:                                  # flat, or still looking up the position's ticket
                    sleep(self.cfg["poll_s"])
        except KeyboardInterrupt:
            reason = "Ctrl+C"
        except BaseException as e:
            reason = f"crash: {type(e).__name__}: {e}"
            self.log("error", error=reason)
            raise
        finally:
            self._close_on_exit(sleep)
            self.log("stop", reason=reason, **self.stats)
        return code

    def _close_on_exit(self, sleep=time.sleep) -> None:
        """Whatever ended the loop, try to close the open trade (ExecutorEA's deadline is the backstop)."""
        for _ in range(self.cfg["max_close_attempts"] + 1):   # + 1: a corrected ticket uses one attempt
            if self.trade is None:
                return
            try:
                self.close_trade()
            except Exception as e:
                self.log("error", error=f"close on exit failed: {type(e).__name__}: {e}")
                sleep(0.5)
            else:
                if self.trade is not None:             # failed: wait until its retry is due
                    sleep(max(0.0, self.trade.close_at - self.mono()))
        if self.trade is not None:
            self.log("error", error=f"ticket {self.trade.ticket} may still be open: ExecutorEA closes it at its deadline")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="paper-trade on live quotes, send no orders")
    ap.add_argument("--minutes", type=float, help="stop after this many minutes")
    ap.add_argument("--symbol", help="override [scalper] symbol")
    ap.add_argument("--hold", type=float, help="seconds to hold each trade (default: [scalper] hold_s)")
    ap.add_argument("--mode", choices=MODES, help="override [scalper] mode")
    ap.add_argument("--discord", action="store_true", help="send start/stop/limit/error alerts to Discord")
    ap.add_argument("--reset-kill-switch", action="store_true")
    a = ap.parse_args(argv)
    settings = load_settings()
    if a.reset_kill_switch:
        p = STATE_DIR / "risk.json"
        if p.exists():
            st = RiskState.load(p)
            st.killed, st.killed_reason = False, ""
            st.save(p)
        (STATE_DIR / BLOCKED).unlink(missing_ok=True)
        print("scalper kill switch reset")
        return 0
    overrides = {k: v for k, v in {"hold_s": a.hold, "mode": a.mode}.items() if v is not None}
    bridge, execu = MT5Bridge(timeout=10), ExecClient(timeout=10)
    if not a.dry_run:
        why = execu.not_ready()
        if why is None and OpenLedger(STATE_DIR.parent).record is not None:
            why = "the gold trader or the pipeline test has an order whose outcome is not known yet"
        if why is None and not execu.acquire_orders():
            why = "another program is already allowed to open orders. Stop it first"
        if why is not None:
            print(f"ExecutorEA not ready: {why}.", file=sys.stderr)
            return 2
    alert = None
    if a.discord:
        from bot.alerts import discord_alert as alert
    sc = Scalper(settings, bridge, execu, symbol=a.symbol, dry_run=a.dry_run, alert=alert, overrides=overrides)
    try:
        if sc.risk.state.killed:
            if not a.dry_run:
                sc._close_positions(sc.my_positions(), "kill switch tripped (startup)")
            sc.log("stop", reason="kill switch is tripped; run --reset-kill-switch after review")
            return 3
        if not a.dry_run:                              # closing is always allowed, trading is not
            good, why = approved(sc.describe(), settings)
            if not good:
                sc.log("stop", reason=f"strategy refused: {why}")
                print(f"REFUSED: {why}", file=sys.stderr)
                return 4
        return sc.run(a.minutes)
    finally:
        sc.close()


if __name__ == "__main__":
    raise SystemExit(main())
