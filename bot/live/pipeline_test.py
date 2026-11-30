"""One tiny DEMO test trade through the full live chain (not a strategy trade).

    .venv/bin/python -m bot.live.pipeline_test

Waits for the market to be open with a normal spread, then: ExecClient -> ExecutorEA opens
BUY 0.01 XAUUSDm with a $10 stop-loss and a 3-minute deadline; the bot does NOT close it:
ExecutorEA's deadline enforcement must. Verifies fill, position (volume, SL, deadline comment),
slippage, the automatic close, the closing deal, that the order was executed exactly ONCE, and that no
bot position or order remains. A failed or missing answer is never read as "not executed": the test
keeps looking in MT5 until the outcome is proven. Exactly one open is sent per run.
Result (always written): state/pipeline_test.json.
Exit codes: 0 pass, 1 fail, 2 not started (nothing sent), 4 outcome UNKNOWN (look in MT5).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bot.live.open_ledger import HORIZON_S, LOOKUP_GAP_S, OpenLedger  # noqa: E402
from bot.live.trader import MAGIC, STATE_DIR, ExecClient, in_trade_session, open_request  # noqa: E402
import pandas as pd  # noqa: E402
from bot.config import SymbolSpec  # noqa: E402
from bot.mt5_bridge import BridgeError, MT5Bridge  # noqa: E402

VOLUME, HOLD_S, EXPIRY_S, CLOSE_GRACE_S = 0.01, 180, 30, 90
POLL_S = 3.0


class NotStarted(Exception):
    """Nothing was sent."""


def bot_exposure(b: MT5Bridge) -> list:
    return [p for p in b.positions()["positions"] if int(p.get("magic", 0)) == MAGIC] + \
           [{**o, "pending": True} for o in b.orders()["orders"] if int(o.get("magic", 0)) == MAGIC]


def ours(exposure: list, sid: str) -> list:
    return [p for p in exposure if str(p.get("comment", "")).startswith(f"b:{sid}:")]


def settle_earlier(ex, ledger: OpenLedger, sleep, now) -> None:
    """An earlier run (or the trader) left an order with an unknown outcome: prove it ended, or do not start."""
    give_up = now() + LOOKUP_GAP_S + 15
    while ledger.record is not None:
        outcome, info = ledger.settle(ex, now())
        if outcome in ("closed", "never_sent", "not_found"):
            ledger.clear()
        elif outcome == "open" or now() > give_up:
            raise NotStarted(f"an earlier order ({ledger.record['sid']}) is open or has an unknown outcome: {info}")
        else:
            sleep(POLL_S)


def preflight(b, ex, ledger: OpenLedger, sleep, now) -> None:
    if b.account()["trade_mode"] != "ACCOUNT_TRADE_MODE_DEMO":
        raise NotStarted("not a demo account")
    why = ex.not_ready()
    if why:
        raise NotStarted(why)
    if not ex.acquire_orders():
        raise NotStarted("another program is already allowed to open orders")
    settle_earlier(ex, ledger, sleep, now)
    if bot_exposure(b):
        raise NotStarted("bot positions/orders already open; the test needs a flat account")


def wait_for_market(b, symbol: str, sessions, max_spread: float, sleep, now) -> dict:
    """Up to 2 h: the broker's trading session is open (not just quotes moving), at least 10 min after
    the reopen, with a fresh quote and a normal spread."""
    give_up = now() + 7200
    while True:
        q = b.quote(symbol)
        offset = int(q.get("server_gmt_offset_minutes", 0))
        server_now = pd.Timestamp(now(), unit="s") + pd.Timedelta(minutes=offset)
        fresh = abs(now() * 1000 - float(q["time_msc"])) < 120_000
        if in_trade_session(sessions, server_now) and fresh and float(q["spread"]) <= max_spread:
            return q
        if now() > give_up:
            raise NotStarted(f"market closed or spread too wide (last {q})")
        sleep(15)


def follow(b, ex, ledger: OpenLedger, sid: str, deadline: int, sl: float, digits: int, out: dict, sleep, now) -> None:
    """Watch the order until its end is PROVEN (or the horizon passes). Never sends an open or a close."""
    checks, seen, last_error = out["checks"], None, None
    t_end = max(deadline + CLOSE_GRACE_S, ledger.record["sent_at"] + HORIZON_S + 2 * CLOSE_GRACE_S)
    while True:
        try:
            mine = ours(bot_exposure(b), sid)                    # raises if MT5 does not answer
            if len(mine) > 1:
                checks["only_one_position"] = False
                out["duplicate_tickets"] = [p.get("ticket") for p in mine]
            filled = [p for p in mine if not p.get("pending")]
            if filled and seen is None:
                seen = p = filled[0]
                out["position"] = {k: p.get(k) for k in ["ticket", "type", "volume", "price_open", "sl", "tp", "comment"]}
                checks["volume_ok"] = abs(float(p["volume"]) - VOLUME) < 1e-9
                checks["stop_loss_set"] = abs(float(p["sl"]) - sl) < 10 ** -digits
            if not mine:
                outcome, info = ledger.settle(ex, now())
                out["settle"] = info
                if outcome in ("closed", "never_sent", "not_found"):
                    out["outcome"] = outcome
                    checks["position_found"] = seen is not None
                    if outcome == "closed":
                        checks["executed_exactly_once"] = info["deals"] == 1
                        out["closed_seconds_after_deadline"] = round(now() - deadline, 1)
                        checks["ea_closed_at_deadline"] = -5 <= now() - deadline <= CLOSE_GRACE_S
                    ledger.clear()
                    return
        except (BridgeError, OSError, KeyError, TypeError, ValueError) as e:
            last_error = f"{type(e).__name__}: {e}"               # no answer is not "no position"
        if now() > t_end:
            out["outcome"], out["last_error"] = "unknown", last_error
            return
        sleep(POLL_S)


def run(b, ex, ledger: OpenLedger, symbol: str, sl_dist: float, max_spread: float, out: dict,
        sleep=time.sleep, now=time.time) -> None:
    preflight(b, ex, ledger, sleep, now)
    s = b.spec(symbol)
    spec = SymbolSpec(symbol, float(s["contract_size"]), int(s["digits"]), float(s["point"]),
                      float(s["volume_min"]), float(s["volume_step"]), float(s["volume_max"]),
                      s["profit_currency"], s["margin_currency"], True)
    q = wait_for_market(b, symbol, s.get("trade_sessions_server_time"), max_spread, sleep, now)
    preflight(b, ex, ledger, sleep, now)                          # again: the wait can take two hours
    bid, ask = float(q["bid"]), float(q["ask"])
    sl = round(bid - sl_dist, spec.digits)
    t = int(now())
    sid, deadline = "t" + uuid.uuid4().hex[:15], t + HOLD_S
    request = open_request(sid, symbol, 1, VOLUME, sl, 0.0, t + EXPIRY_S, deadline, spec)
    ledger.begin(sid, symbol, t + EXPIRY_S, t, deadline=deadline)   # write-ahead; OSError: nothing was sent
    out.update(signal_id=sid, quote_at_send={"bid": bid, "ask": ask}, sl=sl, deadline_utc=deadline)
    res = ex.send(*request)
    out["open"] = res
    if res.get("not_sent"):
        ledger.clear()
        raise NotStarted(res.get("error"))
    out["checks"]["order_accepted"] = bool(res.get("ok"))
    if res.get("fill_price") is not None:
        out["slippage"] = round(float(res["fill_price"]) - ask, spec.digits)
    # whatever the answer was: look in MT5. The test does NOT close: ExecutorEA must, at the deadline
    sleep(1.0)
    follow(b, ex, ledger, sid, deadline, sl, spec.digits, out, sleep, now)
    if out.get("position"):
        deals = [d for d in b.history(1)["deals"] if int(d.get("position_id", 0)) == int(out["position"]["ticket"])]
        out["deals"] = deals
        out["net_profit_usd"] = round(sum(float(d["profit"]) + float(d["commission"]) + float(d["swap"]) for d in deals), 2)
    out["checks"]["flat_afterwards"] = not bot_exposure(b)


REQUIRED = ["order_accepted", "position_found", "volume_ok", "stop_loss_set", "executed_exactly_once",
            "ea_closed_at_deadline", "flat_afterwards"]


def verdict(out: dict, ledger: OpenLedger) -> tuple[int, str]:
    c = out["checks"]
    if ledger.record is not None:
        return 4, f"UNKNOWN: order {ledger.record['sid']} may have been executed. Look in MT5; nothing more will be opened."
    if out.get("outcome") == "closed" and all(c.get(k) is True for k in REQUIRED) and all(c.values()) and "error" not in out:
        return 0, "PASS"
    failed = [k for k in REQUIRED if c.get(k) is not True] + [k for k, v in c.items() if k not in REQUIRED and not v]
    return 1, f"FAIL (outcome: {out.get('outcome')}): {', '.join(failed) or out.get('error')}"


def main(argv=None, b=None, ex=None, state_dir: Path = STATE_DIR, sleep=time.sleep, now=time.time) -> int:
    # --symbol BTCUSDm --sl-dist 300 --max-spread 25: test the order path on another symbol
    # (e.g. bitcoin, which trades on weekends). Defaults are the original gold test.
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbol", default="XAUUSDm")
    ap.add_argument("--sl-dist", type=float, default=10.0, help="stop-loss distance in price units")
    ap.add_argument("--max-spread", type=float, default=0.40, help="wait until the spread is at most this")
    a = ap.parse_args(argv)
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    b, ex = b or MT5Bridge(timeout=10), ex or ExecClient(timeout=15)
    ledger = OpenLedger(state_dir)
    out = {"started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "symbol": a.symbol, "checks": {}}
    name = "pipeline_test.json" if a.symbol == "XAUUSDm" else f"pipeline_test_{a.symbol}.json"
    code = 1
    try:
        try:
            run(b, ex, ledger, a.symbol, a.sl_dist, a.max_spread, out, sleep, now)
            code, out["result"] = verdict(out, ledger)
        except NotStarted as e:
            code, out["result"] = 2, f"NOT STARTED, nothing was sent: {e}"
        except BaseException as e:                               # Ctrl+C included
            out["error"] = f"{type(e).__name__}: {e}"
            if "open" not in out and "signal_id" not in out and ledger.record is None:
                code, out["result"] = 2, f"NOT STARTED, nothing was sent: {out['error']}"
            else:
                code, out["result"] = verdict(out, ledger)
            if not isinstance(e, (Exception, KeyboardInterrupt)):
                raise
    finally:
        text = json.dumps(out, indent=1, default=str)
        print(text)
        (state_dir / name).write_text(text, encoding="utf-8")
        ex.release_orders()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
