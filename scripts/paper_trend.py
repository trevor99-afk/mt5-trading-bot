"""Paper runner for the DailyTrend strategy on live MT5 prices. It has no way to send an order.

Double-click START-PAPER-TREND.bat, or:  .venv/Scripts/python.exe scripts/paper_trend.py

One paper trade per trading day: entry right after 19:00 New York, stop from the strategy, exit at the stop
or before the daily rollover. Size: the same risk rule as the live bot (risk_per_trade_pct of the demo
equity). Fills at the quoted bid/ask; the stop is checked every few seconds, so a fast move through it is
filled at the next quote. The open paper trade survives a restart (state/paper_trend/position.json).
Log: state/paper_trend/log.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from bot.config import SymbolSpec, load_settings  # noqa: E402
from bot.files import replace_file  # noqa: E402
from bot.keep_awake import allow_sleep, keep_awake, on_battery  # noqa: E402
from bot.live.trader import bars_from_mt5, now_utc, try_lock, unlock  # noqa: E402
from bot.mt5_bridge import BridgeError, MT5Bridge  # noqa: E402
from bot.risk.engine import RiskEngine, RiskState  # noqa: E402
from bot.sessions import NEW_YORK, flat_deadline_utc, to_utc, trading_day_of  # noqa: E402
from bot.strategies.daily_trend import ENTRY_AT, DailyTrend  # noqa: E402
from paper_bot import money, wait_for_bridge  # noqa: E402

STATE_DIR = ROOT / "state" / "paper_trend"
SYMBOL = "XAUUSDm"
BARS = 4500                    # hourly bars: about 195 trading days
ENTRY_WINDOW = pd.Timedelta(seconds=60)      # like the backtest: a later fill is another trade
MAX_QUOTE_AGE_S = 120
DEMO = "ACCOUNT_TRADE_MODE_DEMO"


def entry_time(day) -> pd.Timestamp:
    return to_utc(day - timedelta(days=1), ENTRY_AT, NEW_YORK)


class PaperTrend:
    def __init__(self, settings: dict, bridge, state_dir: Path = STATE_DIR, clock=now_utc, strategy: DailyTrend | None = None):
        self.settings, self.bridge, self.clock = settings, bridge, clock
        self.strategy = strategy or DailyTrend(symbols=[SYMBOL])
        self.dir = Path(state_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.pos_path, self.log_path = self.dir / "position.json", self.dir / "log.jsonl"
        self._lock = open(self.dir / "paper_trend.lock", "a+")
        if not try_lock(self._lock):
            self._lock.close()
            raise SystemExit("the trend paper bot is already running")
        acct = bridge.account()
        if acct.get("trade_mode") != DEMO:
            self.close()
            raise SystemExit(f"MT5 account is {acct.get('trade_mode')}, not DEMO")
        s = bridge.spec(SYMBOL)
        self.spec = SymbolSpec(SYMBOL, float(s["contract_size"]), int(s["digits"]), float(s["point"]), float(s["volume_min"]),
                               float(s["volume_step"]), float(s["volume_max"]), s["profit_currency"], s["margin_currency"], True)
        self.state = json.loads(self.pos_path.read_text()) if self.pos_path.exists() else {"position": None, "last_day": None}
        self.next_status = None

    def close(self) -> None:
        if not self._lock.closed:
            unlock(self._lock)
            self._lock.close()

    def save(self, **change) -> None:
        """Disk first, memory second: if the write fails, nothing happened (and it is tried again)."""
        new = {**self.state, **change}
        tmp = self.pos_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(new))
        replace_file(tmp, self.pos_path)
        self.state = new

    def log(self, event: str, text: str, **data) -> None:
        rec = {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": event, **data}
        try:
            with self.log_path.open("a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
        except OSError as e:
            print(f"(log line not saved: {e})", file=sys.stderr)
        print(f"{datetime.now():%H:%M:%S}  {text}", flush=True)

    # ------------------------------------------------------------------ data
    def bars(self, now: pd.Timestamp) -> pd.DataFrame:
        r = self.bridge.rates(SYMBOL, "H1", BARS)
        b = bars_from_mt5(r, int(r.get("server_gmt_offset_minutes", 0)), self.spec.point)
        b["close_time"] = b.index + pd.Timedelta(hours=1)
        return b[b["close_time"] <= now]

    def quote(self, now: pd.Timestamp) -> tuple[float, float] | None:
        q = self.bridge.quote(SYMBOL)
        age = abs(now.timestamp() - float(q["time_msc"]) / 1000 + int(q.get("server_gmt_offset_minutes", 0)) * 60)
        return None if age > MAX_QUOTE_AGE_S else (float(q["bid"]), float(q["ask"]))

    # ------------------------------------------------------------------ one cycle
    def step(self) -> None:
        now = self.clock()
        if self.state["position"]:
            self.manage(now)
        else:
            self.maybe_open(now)
        if self.next_status is None or now >= self.next_status:
            self.next_status = now + pd.Timedelta(minutes=10)
            self.status(now)

    def maybe_open(self, now: pd.Timestamp) -> None:
        day = trading_day_of(now)
        t = entry_time(day)
        if day.weekday() >= 5 or str(day) == self.state["last_day"] or not t <= now <= t + ENTRY_WINDOW:
            return
        bars = self.bars(now)
        sig = [s for s in self.strategy.generate({SYMBOL: bars}) if s.time == t]
        if not sig:
            return                                                # bar not there yet: try again until the window ends
        q = self.quote(now)
        if q is None:
            return
        bid, ask = q
        s = sig[0]
        entry = ask if s.side == 1 else bid
        sl = round(s.stop_loss, self.spec.digits)
        equity = float(self.bridge.account()["equity"])
        size = RiskEngine(self.settings["risk"], "USD", RiskState(peak_equity=equity), 0.0).size(self.spec, entry, sl, equity, 0.0)
        usual, mult = float(bars["spread_mean"].iloc[-24:].median()), self.settings["risk"]["spread_filter_mult"]
        why = size.reason if size.volume == 0 else ""
        if (s.side == 1 and sl >= bid) or (s.side == -1 and sl <= ask):
            why = "price is already beyond the stop"
        elif usual > 0 and ask - bid > mult * usual:              # the backtest skips these too
            why = f"spread {ask - bid:.2f} is more than {mult:g} x the usual {usual:.2f}"
        if why:
            self.save(last_day=str(day))                          # one decision per day, whatever comes of it
            return self.log("skipped", f"no trade today: {why}", day=day)
        rc = self.settings["risk"]
        p = {"side": s.side, "volume": size.volume, "entry": entry, "sl": sl, "opened": now.isoformat(),
             "exit_at": flat_deadline_utc(day, rc["flat_buffer_min"], rc["friday_flat_buffer_min"]).isoformat()}
        self.save(position=p, last_day=str(day))
        self.log("paper_open", f"paper {'BUY' if s.side == 1 else 'SELL'} {p['volume']} gold at {entry}, stop {sl}, "
                 f"risk about ${size.risk_amount:.0f}, closes at the latest {p['exit_at'][:16]} UTC", day=day, **p)

    def manage(self, now: pd.Timestamp) -> None:
        p = self.state["position"]
        due = now >= pd.Timestamp(p["exit_at"])
        q = self.quote(now)
        if q is None:
            return                                                # no fresh price: nothing can be decided
        price = q[0] if p["side"] == 1 else q[1]
        hit = price <= p["sl"] if p["side"] == 1 else price >= p["sl"]
        if not (hit or due):
            return
        pnl = round(p["side"] * (price - p["entry"]) * p["volume"] * self.spec.contract_size, 2)
        self.save(position=None)
        self.log("paper_close", f"paper close at {price} ({'stop' if hit else 'end of day'}): {money(pnl)}", exit=price,
                 reason="stop" if hit else "time", pnl_usd=pnl, closed=now.isoformat(), **p)

    def status(self, now: pd.Timestamp) -> None:
        p = self.state["position"]
        if p:
            q = self.quote(now)
            price = None if q is None else (q[0] if p["side"] == 1 else q[1])
            now_pnl = "price not fresh" if price is None else money(p["side"] * (price - p["entry"]) * p["volume"] * self.spec.contract_size)
            return self.log("status", f"open paper {'BUY' if p['side'] == 1 else 'SELL'} {p['volume']} from {p['entry']}: now {now_pnl}")
        day = trading_day_of(now)
        t = entry_time(day)
        while t + ENTRY_WINDOW < now or day.weekday() >= 5 or str(day) == self.state["last_day"]:
            day += timedelta(days=1)
            t = entry_time(day)
        self.log("status", f"waiting. Next decision: {t:%a %d %b %H:%M} UTC")

    def run(self, minutes: float | None = None, sleep=time.sleep, mono=time.monotonic) -> int:
        end = mono() + minutes * 60 if minutes else None
        while end is None or mono() < end:
            try:
                self.step()
            except (BridgeError, OSError) as e:
                self.log("error", f"trying again: {e}", error=str(e))
                sleep(5)
            sleep(3)
        return 0


def main(argv=None, bridge=None, state_dir: Path = STATE_DIR) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float)
    ap.add_argument("--wait", type=float, default=30.0, help="minutes to wait for MT5 (default 30)")
    a = ap.parse_args(argv)
    bridge = bridge or MT5Bridge(timeout=20)
    print("PAPER BOT (gold, daily trend): one paper trade a day. It cannot send orders.\n", flush=True)
    bot = None
    try:
        if not wait_for_bridge(bridge, a.wait):
            return 2
        bot = PaperTrend(load_settings(), bridge, state_dir)
        bot.log("start", f"Started. PAPER ONLY. Strategy: {bot.strategy.describe()}", strategy=bot.strategy.describe())
        awake = keep_awake()                                      # owner, 2026-11-30: "keep awake"
        bot.log("keep_awake", "The PC will not go to sleep by itself while this window is open (the screen may turn off)."
                if awake else "WARNING: Windows refused to stay awake. Set Sleep to Never.", ok=awake, on_battery=on_battery())
        if on_battery():
            print("          The PC is on BATTERY: plug it in, or it can still sleep or run empty.", flush=True)
        return bot.run(a.minutes)
    except KeyboardInterrupt:
        print("Stopped. An open paper trade is kept and continues at the next start.")
        return 0
    except (BridgeError, SystemExit, OSError, ValueError) as e:
        print(f"\nNot running: {e}", flush=True)
        return 2
    finally:
        allow_sleep()
        if bot is not None:
            bot.close()


if __name__ == "__main__":
    raise SystemExit(main())
