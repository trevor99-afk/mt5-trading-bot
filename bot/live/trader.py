"""Live (DEMO) trader: strategy -> risk engine -> ExecutorEA.

    .venv/bin/python -m bot.live.trader --dry-run      # compute and log, send nothing
    .venv/bin/python -m bot.live.trader                # paper trade on the Exness demo account

Same Strategy and RiskEngine code as the backtests. Data comes from BridgeEA (read-only),
orders go to ExecutorEA (demo-only, mandatory SL, deadline enforcement in MT5).

Safety:
- refuses to run unless MT5 reports a DEMO account (and ExecutorEA re-checks per order);
- risk state (daily limit, kill switch, trades today) is persisted in state/risk_live.json;
  a tripped kill switch survives restarts and needs --reset-kill-switch;
- every signal is acted on at most once (state/signals_seen.json) and only while fresh;
- an open whose outcome is not proven blocks every further open, also across restarts (open_ledger.py);
- orders go only to an ExecutorEA with protocol 2 or newer, from one program at a time;
- equity is checked every few seconds: daily limit / kill switch -> close everything.
Everything is logged to state/live_log.jsonl.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

if os.name == "nt":
    import msvcrt
else:
    import fcntl


def try_lock(f) -> bool:
    """Non-blocking exclusive lock on an open file (Windows: msvcrt byte lock; POSIX: flock)."""
    try:
        if os.name == "nt":
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:          # BlockingIOError (POSIX) / PermissionError (Windows) when held
        return False


def unlock(f) -> None:
    try:
        if os.name == "nt":
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(f, fcntl.LOCK_UN)
    except OSError:
        pass


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bot.config import SymbolSpec, load_settings  # noqa: E402
from bot.files import BLOCKED, blocked_reason, mark_blocked, replace_file  # noqa: E402
from bot.live.open_ledger import OpenLedger  # noqa: E402
from bot.mt5_bridge import DEFAULT_FILES_DIR, BridgeError, MT5Bridge  # noqa: E402
from bot.risk.engine import RiskEngine, RiskState  # noqa: E402
from bot.sessions import flat_deadline_utc, is_weekday_trading_day, trading_day_of  # noqa: E402
from bot.strategies.base import Signal, Strategy  # noqa: E402
from bot.validation.approval import approved  # noqa: E402
from bot.strategies.orb import OpeningRangeBreakout  # noqa: E402

STATE_DIR = ROOT / "state"
MAGIC = 20261124
BAR_TF = "M5"
BAR_SECONDS = 300
OPEN_TOKENS = 9                # "open" + 8 args; must equal OPEN_TOKENS in mql5/ExecutorEA.mq5
EXEC_PROTOCOL = 2              # oldest ExecutorEA that may receive orders (older ones can execute one twice)
EXEC_HEARTBEAT_MAX_AGE_S = 5.0
LIMIT_SAVE_RETRY_S = 0.2       # closing positions must not wait long for a busy file
SIGNAL_MAX_AGE_S = 90          # act only on signals from the bar that just closed
ORDER_EXPIRY_S = 30            # ExecutorEA rejects the order after this


def now_utc() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


class ExecClient(MT5Bridge):
    """Same file protocol as BridgeEA, in MQL5/Files/exec/ (ExecutorEA). The only way to send orders:
    an open leaves here only to a running ExecutorEA with EXEC_PROTOCOL or newer, and only from the one
    program that holds exec/client.lock (released by Windows when that program ends). Closes are never
    held back by these checks."""

    def __init__(self, files_dir=None, timeout: float = 10.0):
        super().__init__(files_dir, timeout)
        self.req_dir = self.files_dir / "exec" / "req"
        self.resp_dir = self.files_dir / "exec" / "resp"
        self.heartbeat = self.files_dir / "exec" / "heartbeat.json"
        self._order_lock = None

    def status(self) -> dict | None:
        try:
            hb = json.loads(self.heartbeat.read_text(encoding="latin-1"))
        except (OSError, ValueError):
            return None
        return hb if isinstance(hb, dict) else None

    def not_ready(self, tries: int = 3) -> str | None:
        """Why no order may be sent now, or None. Retries: the heartbeat is being replaced every second."""
        why = None
        for i in range(tries):
            if i:
                time.sleep(0.05)
            try:
                hb, age = self.status(), self.heartbeat_age()
            except OSError:
                hb, age = None, None
            if not hb or age is None or age > EXEC_HEARTBEAT_MAX_AGE_S:
                why = f"ExecutorEA is not running (heartbeat age {age} s): attach it to ONE chart"
            elif hb.get("protocol") is None or int(hb["protocol"]) < EXEC_PROTOCOL:
                why = "ExecutorEA is an old version that can execute one order twice: recompile mql5/ExecutorEA.mq5"
            elif not hb.get("demo"):
                why = "ExecutorEA reports an account that is not DEMO"
            elif not hb.get("algo_trading"):
                why = "Algo Trading is off in MT5"
            else:
                return None
        return why

    def acquire_orders(self) -> bool:
        """Become the only program that may open orders through this MT5 (False: another one is)."""
        if self._order_lock is not None:
            return True
        try:
            path = self.files_dir / "exec" / "client.lock"
            path.parent.mkdir(parents=True, exist_ok=True)
            f = open(path, "a+")
        except OSError:
            return False
        if not try_lock(f):
            f.close()
            return False
        self._order_lock = f
        return True

    def release_orders(self) -> None:
        if self._order_lock is not None:
            unlock(self._order_lock)
            self._order_lock.close()
            self._order_lock = None

    def send(self, *parts) -> dict:
        """Like request(), but failures are returned as {"ok": false}, not raised. For an open, ok=false
        means UNKNOWN (it may have been executed) unless "not_sent" is true."""
        if parts and parts[0] == "open":
            why = self.not_ready()
            if why is None and not self.acquire_orders():
                why = "another program is already allowed to open orders (exec/client.lock)"
            if why is not None:
                return {"ok": False, "not_sent": True, "error": f"not sent: {why}"}
        try:
            res = self.request(*parts)
        except (BridgeError, OSError) as e:
            return {"ok": False, "error": str(e)}
        if not isinstance(res, dict):
            return {"ok": False, "error": f"unexpected answer {res!r}"[:200]}
        res.pop("not_sent", None)                                # only this client may claim that
        if res.get("id") != str(parts[1]):
            return {"ok": False, "error": f"answer for another request: {res}"[:200]}
        if res.get("ok") is not True:
            return {**res, "ok": False}
        return res


DAY_KEYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


def in_trade_session(sessions: dict | None, server_time: pd.Timestamp, open_buffer_min: int = 10,
                     close_buffer_min: int = 5) -> bool:
    """True if server_time is inside a broker trading session (from BridgeEA spec), away from
    the session edges (spreads are wide right after the reopen). Moving quotes alone do NOT mean
    the market accepts orders (learned 2026-11-24: Exness rejected 'session closed' during the
    daily break while quotes kept updating)."""
    if not sessions:
        return True                    # no schedule known: rely on the broker's own rejection
    day = sessions.get(DAY_KEYS[server_time.weekday()], [])
    minute = server_time.hour * 60 + server_time.minute
    for start, end in day:
        h1, m1 = map(int, start.split(":"))
        h2, m2 = map(int, end.split(":"))
        if h1 * 60 + m1 + open_buffer_min <= minute < h2 * 60 + m2 - close_buffer_min:
            return True
    return False


def volume_str(volume: float, step: float) -> str:
    """Format a lot size with exactly the step's decimals, never rounding up."""
    decimals = max(0, -int(math.floor(math.log10(step) + 1e-9)))
    units = math.floor(volume / step + 1e-9)
    return f"{units * step:.{decimals}f}"


def open_request(sid: str, symbol: str, side: int, volume: float, sl: float, tp: float,
                 expiry: int, deadline: int, spec: SymbolSpec) -> list:
    parts = ["open", sid, symbol, "buy" if side == 1 else "sell", volume_str(volume, spec.volume_step),
             f"{sl:.{spec.digits}f}", f"{tp:.{spec.digits}f}", int(expiry), int(deadline)]
    assert len(parts) == OPEN_TOKENS
    return parts


def signal_id(sig: Signal) -> str:
    key = f"{sig.symbol}|{sig.side}|{pd.Timestamp(sig.time).isoformat()}|{sig.tag}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def bars_from_mt5(resp: dict, offset_min: int, point: float) -> pd.DataFrame:
    """BridgeEA rates -> the backtest bar format (UTC open_time index, bid OHLC, close_time)."""
    cols = ["time", "open", "high", "low", "close", "tick_count", "spread_points"]
    df = pd.DataFrame(resp["bars"], columns=cols)
    t = pd.to_datetime(df["time"], format="%Y.%m.%d %H:%M:%S").dt.tz_localize("UTC")
    t = t - pd.Timedelta(minutes=offset_min)                  # server time -> UTC
    spread = df["spread_points"].astype(float) * point
    out = pd.DataFrame({
        "open": df["open"].astype(float), "high": df["high"].astype(float),
        "low": df["low"].astype(float), "close": df["close"].astype(float),
        "ask_open": df["open"] + spread, "ask_high": df["high"] + spread,
        "ask_low": df["low"] + spread, "ask_close": df["close"] + spread,
        "spread_mean": spread, "spread_max": spread, "tick_count": df["tick_count"].astype("int64"),
    })
    out.index = pd.DatetimeIndex(t, name="open_time")
    out["close_time"] = out.index + pd.Timedelta(seconds=BAR_SECONDS)
    return out


class LiveTrader:
    def __init__(self, strategy: Strategy, symbols: list[str], settings: dict, bridge: MT5Bridge,
                 execu: ExecClient, state_dir: Path = STATE_DIR, dry_run: bool = False,
                 alert=None, clock=now_utc):
        self.strategy, self.symbols, self.settings = strategy, symbols, settings
        self.bridge, self.exec, self.dry_run, self.alert, self.clock = bridge, execu, dry_run, alert, clock
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.risk_path = self.state_dir / "risk_live.json"
        self.seen_path = self.state_dir / "signals_seen.json"
        self.log_path = self.state_dir / "live_log.jsonl"
        # one trader per state directory: a second instance would race on the risk state
        # "a+" never truncates a file another process holds locked (matters on Windows)
        self._lock = open(self.state_dir / "trader.lock", "a+")
        if not try_lock(self._lock):
            self._lock.close()
            raise SystemExit("another live trader is already running on this state directory")
        acct = bridge.account()
        if acct.get("trade_mode") != "ACCOUNT_TRADE_MODE_DEMO":
            raise SystemExit(f"REFUSING TO TRADE: MT5 account is {acct.get('trade_mode')}, not DEMO")
        if acct.get("currency") != settings["account"]["currency"]:
            raise SystemExit(f"account currency {acct.get('currency')} != settings {settings['account']['currency']}")
        state = RiskState.load(self.risk_path) if self.risk_path.exists() else RiskState(peak_equity=float(acct["equity"]))
        if blocked_reason(self.state_dir):
            state.killed, state.killed_reason = True, blocked_reason(self.state_dir)
        self.risk = RiskEngine(settings["risk"], acct["currency"], state, settings["account"]["commission_per_lot_side"])
        self.seen: set[str] = set(json.loads(self.seen_path.read_text())) if self.seen_path.exists() else set()
        self.ledger = OpenLedger(self.state_dir)                  # refuses to start if its file is unreadable
        self._ledger_why = None
        self.specs = {s: self._spec(s) for s in symbols}
        self.sessions = {s: bridge.spec(s).get("trade_sessions_server_time") for s in symbols}
        self.offset_min = int(bridge.ping().get("server_gmt_offset_minutes", 0))
        self.last_bar_close: dict[str, pd.Timestamp] = {}
        self.log("start", dry_run=dry_run, strategy=strategy.describe(), symbols=symbols,
                 equity=acct["equity"], server=acct.get("server"), killed=state.killed,
                 unresolved=self.ledger.record)

    # ------------------------------------------------------------------ utils
    def _spec(self, sym: str) -> SymbolSpec:
        s = self.bridge.spec(sym)
        return SymbolSpec(sym, float(s["contract_size"]), int(s["digits"]), float(s["point"]),
                          float(s["volume_min"]), float(s["volume_step"]), float(s["volume_max"]),
                          s["profit_currency"], s["margin_currency"], True, s.get("description", ""))

    def log(self, event: str, **data) -> None:
        rec = {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": event, **data}
        with self.log_path.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        print(json.dumps(rec, default=str), flush=True)
        if self.alert and event in {"open", "open_failed", "risk_close_all", "kill_switch", "daily_limit",
                                    "error", "start", "stop", "open_unresolved", "open_settled"}:
            try:
                self.alert(f"[trading-bot DEMO] {event}: " + json.dumps(data, default=str)[:900])
            except Exception:
                pass

    def save(self) -> None:
        self.risk.state.save(self.risk_path)
        tmp = self.seen_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(sorted(self.seen)))
        replace_file(tmp, self.seen_path)

    def bot_positions(self) -> list[dict]:
        """Open bot positions plus pending bot orders: a "placed" order counts as exposure
        until it resolves (Codex review: otherwise a second signal could slip past the cap)."""
        pos = [p for p in self.bridge.positions()["positions"] if int(p.get("magic", 0)) == MAGIC]
        pending = [{**o, "pending": True} for o in self.bridge.orders()["orders"] if int(o.get("magic", 0)) == MAGIC]
        return pos + pending

    # ------------------------------------------------------------------ one cycle
    def check_equity(self) -> float:
        acct = self.bridge.account()
        if acct.get("trade_mode") != "ACCOUNT_TRADE_MODE_DEMO":
            raise SystemExit("account is no longer DEMO: stopping")
        equity = float(acct["equity"])
        now = self.clock()
        self.risk.new_day(trading_day_of(now).isoformat(), equity)
        rec = self.ledger.record                    # a crash between the two writes must not lose the count
        if rec and rec.get("day") == self.risk.state.day:
            self.risk.state.trades_today = max(self.risk.state.trades_today, int(rec.get("trades_today", 0)))
        kind = self.risk.check_equity(equity)
        if kind:
            failed = None
            try:                                    # on disk BEFORE closing: a crash must not forget it (Codex)
                self.risk.state.save(self.risk_path, LIMIT_SAVE_RETRY_S)
            except OSError as e:
                failed = e
                mark_blocked(self.state_dir, f"{kind} limit at equity {equity} could not be saved: {e}")
            self.log("kill_switch" if kind == "kill" else "daily_limit", equity=equity,
                     peak=self.risk.state.peak_equity, day_start=self.risk.state.day_start_equity)
            if not self.dry_run:
                self.close_all("kill switch" if kind == "kill" else "daily loss limit")
            if failed is not None:
                raise failed
        self.save()
        return equity

    def close(self) -> None:
        if not self._lock.closed:
            unlock(self._lock)
            self._lock.close()

    def step(self) -> None:
        equity = self.check_equity()
        self.settle_unresolved()
        self.offset_min = int(self.bridge.ping().get("server_gmt_offset_minutes", self.offset_min))
        now = self.clock()
        for sym in self.symbols:
            self._symbol_step(sym, now, equity)

    def _symbol_step(self, sym: str, now: pd.Timestamp, equity: float) -> None:
        spec = self.specs[sym]
        resp = self.bridge.rates(sym, BAR_TF, 8000)
        bars = bars_from_mt5(resp, int(resp.get("server_gmt_offset_minutes", self.offset_min)), spec.point)
        bars = bars[bars["close_time"] <= now]                     # closed bars only
        if bars.empty:
            return
        last_close = bars["close_time"].iloc[-1]
        if self.last_bar_close.get(sym) == last_close:
            return                                                 # nothing new
        self.last_bar_close[sym] = last_close
        for sig in self.strategy.generate({sym: bars}):
            if sig.time != last_close or (now - sig.time).total_seconds() > SIGNAL_MAX_AGE_S:
                continue
            sid = signal_id(sig)
            if sid in self.seen:
                continue
            self.seen.add(sid)
            self.save()
            self.execute(sig, sid, bars, equity)

    # ------------------------------------------------------------------ orders
    def settle_unresolved(self) -> bool:
        """True if no open order has an unknown outcome. Otherwise ask ExecutorEA; entries stay blocked
        until the outcome is proven."""
        rec = self.ledger.record
        if rec is None:
            return True
        if self.dry_run:                                         # a dry run sends nothing at all
            return False
        outcome, info = self.ledger.settle(self.exec, self.clock().timestamp())
        if outcome is None:
            if info.get("why") != self._ledger_why:              # log changes, not every 5 seconds
                self.log("open_unresolved", signal_id=rec["sid"], **info)
                self._ledger_why = info.get("why")
            return False
        self.log("open_settled", signal_id=rec["sid"], outcome=outcome, **info)
        if outcome == "open" and (self.risk.state.killed or self.risk.state.day_blocked):
            if not self.close_all("order filled after a limit was hit"):
                return False                                     # stay blocked and try again next cycle
        self._clear_ledger()
        return self.ledger.record is None

    def _clear_ledger(self) -> None:
        try:
            self.ledger.clear()
            self._ledger_why = None
        except OSError as e:
            self.log("error", error=f"cannot remove {self.ledger.path.name}, entries stay blocked: {e}")

    def execute(self, sig: Signal, sid: str, bars: pd.DataFrame, equity: float) -> dict:
        spec = self.specs[sig.symbol]
        now = self.clock()
        tday = trading_day_of(now)
        base = {"signal_id": sid, "symbol": sig.symbol, "side": sig.side, "signal_time": sig.time}
        if not self.dry_run and self.ledger.record is not None:
            return self._reject(base, "unresolved_open")
        if not is_weekday_trading_day(tday):
            return self._reject(base, "not_a_trading_day")
        rc = self.risk.cfg
        deadline = flat_deadline_utc(tday, rc["flat_buffer_min"], rc["friday_flat_buffer_min"])
        if sig.exit_at is not None:
            deadline = min(deadline, pd.Timestamp(sig.exit_at))
        if now >= deadline - pd.Timedelta(minutes=1):
            return self._reject(base, "past_flat_deadline")
        server_now = now.tz_convert("UTC").tz_localize(None) + pd.Timedelta(minutes=self.offset_min)
        if not in_trade_session(self.sessions.get(sig.symbol), server_now):
            return self._reject(base, "market_closed")
        # fresh equity right before the decision: limits may have been crossed since the cycle began
        equity = self.check_equity()
        positions = self.bot_positions()
        q = self.bridge.quote(sig.symbol)
        bid, ask = float(q["bid"]), float(q["ask"])
        ref = float(np.median(bars["spread_mean"].iloc[-288:])) if len(bars) else None
        reason = self.risk.check_entry(sum(p["symbol"] == sig.symbol for p in positions), len(positions),
                                       ask - bid, ref)
        if reason:
            return self._reject(base, reason)
        entry = ask if sig.side == 1 else bid
        sl = round(sig.stop_loss, spec.digits)
        if (sig.side == 1 and sl >= bid) or (sig.side == -1 and sl <= ask):
            return self._reject(base, "invalid_stops")
        if sig.tp_r is not None:
            tp = round(entry + sig.side * sig.tp_r * abs(entry - sl), spec.digits)
        else:
            tp = round(sig.take_profit, spec.digits) if sig.take_profit is not None else 0.0
        open_notional = sum(float(p["volume"]) * self._spec_for(p["symbol"]).contract_size * float(p["price_open"])
                            for p in positions)
        slip = float(self.settings["execution"].get("slippage_points", 0)) * spec.point
        size = self.risk.size(spec, entry, sl, equity, open_notional, slip)
        if size.volume == 0:
            return self._reject(base, size.reason)
        order = {**base, "volume": size.volume, "entry_quote": entry, "bid": bid, "ask": ask, "sl": sl, "tp": tp,
                 "risk_usd": round(size.risk_amount, 2), "deadline_utc": deadline}
        if self.dry_run:
            self.log("would_open", **order)
            return order
        expiry = int(now.timestamp()) + ORDER_EXPIRY_S
        request = open_request(sid, sig.symbol, sig.side, size.volume, sl, tp, expiry, int(deadline.timestamp()), spec)
        # write-ahead: from here on the order counts and is unresolved, whatever happens
        self.risk.state.trades_today += 1
        try:
            self.ledger.begin(sid, sig.symbol, expiry, now.timestamp(), deadline=int(deadline.timestamp()),
                              day=self.risk.state.day, trades_today=self.risk.state.trades_today)
            self.save()
        except OSError as e:
            self.log("error", error=f"cannot save the order record, order NOT sent: {e}")
            return self._reject(base, "cannot_persist")
        res = self.exec.send(*request)
        if res.get("ok"):
            res["confirmed"] = self._confirm_position(sid)
            fill = float(res.get("fill_price", math.nan))
            self.log("open", **order, fill_price=fill, filled_volume=res.get("volume"),
                     partial=res.get("partial"), placed_only=res.get("placed_only"),
                     slippage_points=round(sig.side * (fill - entry) / spec.point, 1),
                     send_ms=res.get("send_ms"), order_ticket=res.get("order"))
            if res["confirmed"] and not res["confirmed"].get("pending"):
                self._clear_ledger()
        else:
            # a refusal, a timeout or a lost answer all mean the same: it may have been executed
            self.log("open_failed", **order, error=res.get("error"), retcode=res.get("retcode"),
                     outcome="not sent" if res.get("not_sent") else "unknown until settled")
            if res.get("not_sent"):
                self._clear_ledger()
        return res

    def _spec_for(self, sym: str) -> SymbolSpec:
        if sym not in self.specs:
            self.specs[sym] = self._spec(sym)
        return self.specs[sym]

    def _confirm_position(self, sid: str, tries: int = 5) -> dict | None:
        """Accepted is not filled: find the actual position the EA opened (comment b:<id>:...)."""
        for _ in range(tries):
            try:
                found = self.bot_positions()
            except BridgeError as e:                              # no answer is not "no position"
                self.log("error", error=f"cannot confirm order {sid}: {e}")
                found = []
            for p in found:
                if str(p.get("comment", "")).startswith(f"b:{sid}:"):
                    self.log("position_confirmed", signal_id=sid, ticket=p.get("ticket"), volume=p.get("volume"),
                             price_open=p.get("price_open"), sl=p.get("sl"), tp=p.get("tp"))
                    return p
            time.sleep(0.5) if not self.dry_run else None
        self.log("error", error=f"order {sid} accepted but no matching position found yet")
        return None

    def close_all(self, reason: str, attempts: int = 3) -> bool:
        """Close every bot position and verify; retry if anything is left."""
        for i in range(attempts):
            res = self.exec.send("closeall", uuid.uuid4().hex[:16])
            left = len(self.bot_positions())
            self.log("risk_close_all", reason=reason, attempt=i + 1, result=res, still_open=left)
            if left == 0:
                return True
            time.sleep(1.0)
        self.log("error", error=f"close-all ({reason}) left {left} position(s) open after {attempts} attempts")
        return False

    def _reject(self, base: dict, reason: str) -> dict:
        self.log("signal_rejected", **base, reason=reason)
        return {"ok": False, "reason": reason}

    # ------------------------------------------------------------------ loop
    def run(self) -> None:
        while True:
            try:
                self.step()
            except BridgeError as e:
                self.log("error", error=str(e))
                time.sleep(20)
                continue
            # wake up just after each 5-minute bar closes; check equity every 5 s meanwhile
            secs = BAR_SECONDS - (time.time() % BAR_SECONDS)
            time.sleep(min(5.0, secs + 1.5) if secs > 1.0 else 1.5)


def rebase_equity(bridge: MT5Bridge, state_dir: Path = STATE_DIR, clock=now_utc) -> int:
    """Explicit, human-triggered: a deposit/withdrawal (or a demo balance reset) is not profit or
    drawdown, so the kill-switch peak and today's daily-loss reference restart from current equity.
    Today's daily-limit block is cleared too (it was measured against the old reference); a tripped
    kill switch is NOT cleared here: that stays a separate, explicit --reset-kill-switch.
    Never automatic (that would let restarts erase a real drawdown)."""
    acct = bridge.account()
    if acct.get("trade_mode") != "ACCOUNT_TRADE_MODE_DEMO":
        print("refused: not a demo account", file=sys.stderr)
        return 2
    open_bot = [p for p in bridge.positions()["positions"] if int(p.get("magic", 0)) == MAGIC] + \
               [o for o in bridge.orders()["orders"] if int(o.get("magic", 0)) == MAGIC]
    if OpenLedger(state_dir).record is not None:
        print("refused: an order's outcome is not known yet", file=sys.stderr)
        return 2
    if open_bot:
        print(f"refused: {len(open_bot)} bot position(s)/order(s) open; rebase only when flat", file=sys.stderr)
        return 2
    eq = float(acct["equity"])
    path = Path(state_dir) / "risk_live.json"
    st = RiskState.load(path) if path.exists() else RiskState(peak_equity=eq)
    before = (st.peak_equity, st.day_start_equity, st.day_blocked)
    st.peak_equity, st.day_start_equity, st.day_blocked = eq, eq, False
    st.day = trading_day_of(clock()).isoformat()
    st.save(path)
    rec = {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": "rebase_equity",
           "equity": eq, "before_peak": before[0], "before_day_start": before[1],
           "before_day_blocked": before[2], "killed": st.killed}
    with (Path(state_dir) / "live_log.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec))
    return 0


def stop_if_killed(trader: LiveTrader, dry_run: bool) -> int:
    """Startup with a tripped kill switch: an earlier close may have failed or the process may
    have died mid-way, so make sure the account is flat before refusing to run."""
    flat = dry_run or trader.close_all("kill switch tripped (startup check)")
    if not dry_run and not trader.settle_unresolved():      # an order may still appear: not proven flat
        flat = False
    trader.log("stop", reason="kill switch is tripped; run --reset-kill-switch after review", flat=flat)
    return 3


def discord_alert(msg: str) -> None:
    from bot.alerts import discord_alert as send_discord_alert
    send_discord_alert(msg)


def make_strategy() -> Strategy:
    # the New York breakout configuration chosen in the most recent walk-forward fold
    return OpeningRangeBreakout(symbols=["XAUUSDm"], session="new_york", range_minutes=60, tp_r=1.0, stop="opposite")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="compute and log, send no orders")
    ap.add_argument("--once", action="store_true", help="run one cycle and exit")
    ap.add_argument("--discord", action="store_true", help="send alerts to the owner's Discord DM")
    ap.add_argument("--reset-kill-switch", action="store_true")
    ap.add_argument("--rebase-equity", action="store_true",
                    help="after a manual demo balance change: reset peak and today's loss reference to the "
                         "current equity (refused while bot positions or orders are open)")
    a = ap.parse_args(argv)
    settings = load_settings()
    if a.reset_kill_switch:
        p = STATE_DIR / "risk_live.json"
        if p.exists():
            st = RiskState.load(p)
            st.killed, st.killed_reason = False, ""
            st.save(p)
        (STATE_DIR / BLOCKED).unlink(missing_ok=True)
        print("kill switch reset")
        return 0
    bridge, execu = MT5Bridge(timeout=10), ExecClient(timeout=10)
    if a.rebase_equity:
        return rebase_equity(bridge)
    if not a.dry_run:
        why = execu.not_ready()
        if why is None and not execu.acquire_orders():
            why = "another program is already allowed to open orders. Stop it first"
        if why is not None:
            print(f"Not started: {why}.", file=sys.stderr)
            return 2
    strategy = make_strategy()
    trader = LiveTrader(strategy, strategy.params["symbols"], settings, bridge, execu, dry_run=a.dry_run,
                        alert=discord_alert if a.discord else None)
    if trader.risk.state.killed:
        return stop_if_killed(trader, a.dry_run)
    if not a.dry_run:                                             # closing is always allowed, trading is not
        good, why = approved(strategy.describe(), settings)
        if not good:
            trader.log("stop", reason=f"strategy refused: {why}")
            trader.close()
            print(f"REFUSED: {why}", file=sys.stderr)
            return 4
    if a.once:
        trader.step()
        return 0
    trader.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
