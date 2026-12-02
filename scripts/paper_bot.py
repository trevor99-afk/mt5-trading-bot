"""Paper bot: the 1-second scalper on live MT5 prices, with no way to send an order.

Double-click START-PAPER-BOT.bat (Bitcoin) or START-PAPER-BOT-GOLD.bat (gold; both may run at once), or:  .venv/Scripts/python.exe scripts/paper_bot.py [--minutes 60]

Same rule and code as bot/live/scalper.py, but it is given NoOrders instead of a connection to
ExecutorEA, so there is nothing it could send an order through. It needs MT5 logged in to the demo
account with BridgeEA on a chart. Trades are simulated at the quoted bid/ask with no order delay and
no slippage, so real results would be somewhat worse. The daily-loss and drawdown limits watch the
real account, which paper trades do not change, so they do not limit paper losses.

--spam (owner, 2026-11-30): one paper trade after another, in the direction of the last 5 seconds' move however
small, no pause between trades, no daily maximum. It exists only here; the live scalper has no such option.
Full log: state/scalper/dry-run/scalper_log.jsonl (gold: state/scalper/XAUUSDm/dry-run/scalper_log.jsonl)
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bot.config import load_settings  # noqa: E402
from bot.live.scalper import STATE_DIR, Scalper  # noqa: E402
from bot.mt5_bridge import BridgeError, MT5Bridge  # noqa: E402

BRIDGE_MAX_AGE_S = 5.0
CLOSE_TIMEOUT_S = 2.0          # longest wait for a paper trade's closing price
MAX_LATE_S = 1.0               # a close later than hold_s + this is not a 1-second result: not counted
SPAM = {"k_spread": 0.0, "cooldown_s": 0.0, "decision_every_s": 0.0, "max_trades_per_day": 1_000_000, "warmup_s": 30}
SYMBOLS = ("BTCUSDm", "XAUUSDm")   # quoted in USD, so the printed $ amounts are right
WAITING_FOR = {"warmup": "collecting prices first", "no_signal": "no quick price move",
               "halted": "startup safety pause (about 1 minute)", "cooldown": "5-second pause after a trade",
               "stale_quote": "prices are not updating", "spread": "spread too wide", "signal_gone": "the move was over before the trade", "weekend": "market closed",
               "market_closed": "market closed", "max_trades_per_day": "daily limit of paper trades reached",
               "near_rollover": "close to the daily rollover", "after_rollover": "just after the daily rollover"}


class OrderAttempt(RuntimeError):
    pass


class NoOrders:
    """Stands in for the ExecutorEA connection. Any attempt to use it is a bug and stops the bot."""

    def __getattr__(self, name):
        raise OrderAttempt(f"paper bot tried to use the order connection ({name})")


def money(x: float) -> str:
    return f"{'-' if x < 0 else '+'}${abs(x):.2f}"


def describe(event: str, d: dict) -> str | None:
    """One plain line per event (None: nothing worth showing)."""
    if event == "start":
        return f"Started on {d['symbol']} (demo account, equity ${d['equity']:,.2f}). PAPER ONLY: no orders are sent."
    if event == "paper_open":
        return f"paper {'BUY ' if d['side'] == 1 else 'SELL'} {d['volume']} at {d['entry_quote']}"
    if event == "paper_close":
        return (f"paper close at {d['exit']}: {money(d['pnl_usd'])}   "
                f"(total {money(d['session_pnl_usd'])} in {d['session_trades']} trades)")
    if event == "paper_unknown":
        return "closing price was missing or too late: this paper trade is not counted"
    if event == "status":
        top = max(d["skips"], key=d["skips"].get) if d["skips"] else ""
        why = f" Waiting: {WAITING_FOR.get(top, top)}." if top else ""
        return f"Running. {d['trades'] - d['unknown_exit']} paper trades, total {money(d['pnl_usd'])}.{why}"
    if event == "signal_rejected":
        return f"signal skipped: {WAITING_FOR.get(d['reason'], d['reason'])}"
    if event == "error":
        return f"PROBLEM: {d['error']}"
    if event in ("daily_limit", "kill_switch"):
        return "The account hit a loss limit, so the bot stopped opening paper trades."
    if event == "stop":
        n = d["trades"] - d["unknown_exit"]
        skipped = f" ({d['unknown_exit']} not counted: closing price missing or late.)" if d["unknown_exit"] else ""
        if not n:
            return f"Stopped. No paper trades were measured, so there is no result yet.{skipped}"
        return (f"Stopped. {n} paper trades, {d['wins']} winners ({100 * d['wins'] / n:.0f}%), "
                f"total {money(d['pnl_usd'])}, average {money(d['pnl_usd'] / n)} per trade. Real fills would be worse.{skipped}")
    return None


class PaperScalper(Scalper):
    def log(self, event: str, **data) -> None:
        with contextlib.redirect_stdout(io.StringIO()):      # JSON goes to the log file only
            try:
                super().log(event, **data)
            except OSError as e:                             # paper only: a busy log file must not end the run
                print(f"(log line not saved: {e})", file=sys.stderr, flush=True)
        line = describe(event, data)
        if line:
            print(f"{datetime.now():%H:%M:%S}  {line}", flush=True)


    def save(self, retry_s: float = 1.0) -> None:
        try:
            super().save(retry_s)
        except OSError as e:                                 # paper only: nothing depends on this file
            print(f"(state not saved, trying again later: {e})", file=sys.stderr, flush=True)

    def close_trade(self) -> None:
        """One bounded try for the closing price. Missing or late -> unknown, never a made-up result."""
        tr, q = self.trade, None
        try:
            with self._bridge_timeout(CLOSE_TIMEOUT_S):
                q = self.poll()
        except BridgeError as e:
            self.log("paper_close_failed", error=str(e))
        if q is None or self.mono() - tr.opened > self.cfg["hold_s"] + MAX_LATE_S:
            self._finish(tr, None, "paper_unknown")
        else:
            self._finish(tr, q.bid if tr.side == 1 else q.ask, "paper_close")


def wait_for_bridge(bridge, minutes: float, sleep=time.sleep, mono=time.monotonic) -> bool:
    end, told = mono() + minutes * 60, False
    while True:
        age = bridge.heartbeat_age()
        if age is not None and age <= BRIDGE_MAX_AGE_S:
            return True
        if mono() >= end:
            print("\nMT5 with BridgeEA did not appear. Nothing was started.", flush=True)
            return False
        if not told:
            print("Waiting for MT5. Please:\n  1. Open MetaTrader 5 and log in to the DEMO account.\n"
                  "  2. Make sure BridgeEA is on one chart.\n"
                  "The paper bot starts by itself when BridgeEA is running. Close this window to cancel.\n", flush=True)
            told = True
        sleep(2.0)


def state_dir_for(symbol: str, spam: bool = False) -> Path:
    """Each symbol and mode has its own state, lock and log, so the paper bots can run at the same time."""
    if spam:
        return STATE_DIR / "spam" / symbol
    return STATE_DIR if symbol == SYMBOLS[0] else STATE_DIR / symbol


def main(argv=None, bridge=None, state_dir: Path | None = None, settings: dict | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, help="stop after this many minutes (default: until you close it)")
    ap.add_argument("--symbol", choices=SYMBOLS, default="BTCUSDm")
    ap.add_argument("--spam", action="store_true", help="paper trades one after another, no signal needed, no daily maximum")
    ap.add_argument("--wait", type=float, default=30.0, help="minutes to wait for MT5 (default 30)")
    a = ap.parse_args(argv)
    state_dir = state_dir or state_dir_for(a.symbol, a.spam)
    bridge = bridge or MT5Bridge(timeout=10)
    print(f"PAPER BOT ({a.symbol}{', SPAM' if a.spam else ''}): 1-second trades on live prices. It cannot send orders.\n", flush=True)
    sc = None
    try:
        if not wait_for_bridge(bridge, a.wait):
            return 2
        sc = PaperScalper(settings or load_settings(), bridge, NoOrders(), symbol=a.symbol, state_dir=state_dir,
                          dry_run=True, overrides=SPAM if a.spam else None)
        if sc.risk.state.killed:
            print("The paper bot's kill switch is on, so it will not start. Ask Claude to review it.")
            return 3
        print("Press Ctrl+C to stop and see the result.\n", flush=True)
        return sc.run(a.minutes)
    except KeyboardInterrupt:
        return 0
    except BridgeError as e:
        print(f"\nMT5 did not answer: {e}", flush=True)
        return 2
    except SystemExit as e:                                  # not a demo account, already running, ...
        print(f"\nNot started: {e}", flush=True)
        return 2
    finally:
        if sc is not None:
            sc.close()


if __name__ == "__main__":
    raise SystemExit(main())
