"""1-second scalper: signal logic and the live loop against stub bridge/executor (no MT5 needed)."""

import json

import pandas as pd
import pytest

from bot.config import load_settings
from bot.live import scalper as scalper_mod
from bot.live.scalper import ID_PREFIX, Scalper
from bot.live.trader import MAGIC, OPEN_TOKENS
from bot.mt5_bridge import BridgeError
from bot.risk.engine import RiskState
from bot.strategies.scalp import Quote, QuoteBuffer, tick_signal

DEMO = "ACCOUNT_TRADE_MODE_DEMO"
GOLD = {"contract_size": 100.0, "digits": 3, "point": 0.001, "volume_min": 0.01, "volume_step": 0.01,
        "volume_max": 200.0, "profit_currency": "USD", "margin_currency": "USD", "description": "Gold",
        "stops_level_points": 0}
OFFSET = 120                       # server GMT+2


class Clk:
    """Monotonic seconds (t) and the matching UTC wall clock."""

    def __init__(self, start="2025-01-15 15:00:00"):          # Wednesday, 10:00 New York
        self.t, self.t0 = 1000.0, pd.Timestamp(start, tz="UTC")

    def mono(self):
        return self.t

    def now(self):
        return self.t0 + pd.Timedelta(seconds=self.t - 1000.0)


class Bridge:
    def __init__(self, clk, equity=500.0, mode=DEMO):
        self.clk, self.equity, self.mode, self.spread = clk, equity, mode, 0.16
        self.mid = lambda t: 2625.0
        self.pos, self.pending, self.frozen, self.tick_t = [], [], False, None

    def account(self):
        return {"trade_mode": self.mode, "currency": "USD", "equity": self.equity, "server": "DEMO-SERVER"}

    def ping(self):
        return {"server_gmt_offset_minutes": OFFSET}

    def spec(self, sym):
        return GOLD

    def positions(self):
        return {"positions": self.pos}

    def orders(self):
        return {"orders": self.pending}

    def quote(self, sym):
        if not self.frozen or self.tick_t is None:
            self.tick_t = self.clk.now()
        m = self.mid(self.clk.t)
        return {"bid": round(m - self.spread / 2, 3), "ask": round(m + self.spread / 2, 3),
                "time_msc": int(self.tick_t.timestamp() * 1000) + OFFSET * 60_000,
                "server_gmt_offset_minutes": OFFSET}


class Exec:
    def __init__(self):
        self.sent, self.br = [], None      # br: the Bridge whose position a successful close removes
        self.close_result = {"ok": True, "result": "closed at 2626.000"}
        self.open_result = None            # None: a normal fill (order ticket 777)
        self.on_open = None                # hook(parts), e.g. to make the position appear in MT5

    def send(self, *parts):
        self.sent.append(parts)
        if parts[0] == "open":
            if self.on_open:
                self.on_open(parts)
            if self.open_result is not None:
                return self.open_result
            return {"ok": True, "fill_price": 2626.10, "order": 777, "volume": float(parts[4]), "send_ms": 90.0}
        if parts[0] == "close":
            if self.close_result.get("ok") and self.br is not None:
                self.br.pos = [p for p in self.br.pos if str(p.get("ticket")) != str(parts[2])]
            return self.close_result
        return {"ok": True, "closed": 0, "still_open": 0}

    def of(self, kind):
        return [p for p in self.sent if p[0] == kind]


def rising(t):
    return 2625.0 + 0.1 * (t - 1000.0)           # 0.5 per 5 s >= 2 x 0.16 spread: buy signal


def make(tmp_path, clk=None, dry_run=False, equity=500.0, mode=DEMO, spec=None, symbol="XAUUSDm", startup_pause=False,
         **over):
    clk = clk or Clk()
    br, ex = Bridge(clk, equity, mode), Exec()
    ex.br = br
    if spec is not None:
        br.spec = lambda sym: spec
    sc = Scalper(load_settings(), br, ex, symbol=symbol, state_dir=tmp_path, dry_run=dry_run, clock=clk.now,
                 mono=clk.mono, overrides={"warmup_s": 10, **over})
    if not startup_pause:                                                # tested on its own below
        sc.halted, sc.halt_until = "", 0.0
    return sc, br, ex, clk


def run_for(sc, clk, seconds, dt=0.25):
    for _ in range(int(round(seconds / dt))):
        clk.t += dt
        sc.step()


def run_until_open(sc, clk, ex, n=1, max_s=60, dt=0.25):
    """Step until the n-th open has been sent (stops right after it)."""
    for _ in range(int(max_s / dt)):
        clk.t += dt
        sc.step()
        if len(ex.of("open")) >= n:
            return
    raise AssertionError(f"no open #{n} within {max_s}s")


def events(tmp_path, name, dry=False):
    path = tmp_path / ("dry-run" if dry else "") / "scalper_log.jsonl"
    return [r for r in map(json.loads, path.read_text().splitlines()) if r["event"] == name]


# ---------------------------------------------------------------- signal logic
def buf_of(points):
    b = QuoteBuffer()
    for t, mid in points:
        b.add(Quote(t, mid - 0.08, mid + 0.08))
    return b


def test_signal_follows_or_fades_a_large_enough_move():
    b = buf_of([(0, 100.0), (3, 100.2), (5, 100.4)])                   # +0.4 over 5 s, spread 0.16
    assert tick_signal(b, 5.0, 5.0, 2.0, "momentum") == 1
    assert tick_signal(b, 5.0, 5.0, 2.0, "fade") == -1
    assert tick_signal(b, 5.0, 5.0, 3.0, "momentum") == 0               # 0.4 < 3 x 0.16
    assert tick_signal(buf_of([(0, 100.4), (5, 100.0)]), 5.0, 5.0, 2.0) == -1


def test_signal_needs_history_covering_the_lookback():
    b = buf_of([(2, 100.0), (5, 101.0)])
    assert tick_signal(b, 5.0, 5.0, 1.0) == 0                           # nothing at or before t=0
    with pytest.raises(ValueError):
        tick_signal(b, 5.0, 1.0, 1.0, "random")


def test_buffer_ignores_repeats_and_returns_the_price_in_force():
    b = QuoteBuffer(keep_s=10)
    assert b.add(Quote(1, 1.0, 1.2)) and not b.add(Quote(1, 1.0, 1.2)) and not b.add(Quote(0.5, 1, 1.2))
    b.add(Quote(4, 2.0, 2.2))
    assert b.at_or_before(3.9).t == 1 and b.at_or_before(0.9) is None
    b.add(Quote(20, 3.0, 3.2))
    assert len(b) == 1 and b.median_spread() == pytest.approx(0.2)    # older than keep_s dropped


# ---------------------------------------------------------------- live loop
def test_refuses_a_real_account(tmp_path):
    with pytest.raises(SystemExit, match="REFUSING"):
        make(tmp_path, mode="ACCOUNT_TRADE_MODE_REAL")
    make(tmp_path)                                                      # lock was released


def test_opens_with_stop_and_deadline_then_closes_after_one_second(tmp_path):
    sc, br, ex, clk = make(tmp_path)
    br.mid = rising
    run_until_open(sc, clk, ex)
    opens = ex.of("open")
    assert len(opens) == 1
    o = opens[0]
    assert len(o) == OPEN_TOKENS and o[1].startswith(ID_PREFIX) and o[3] == "buy" and o[4] == "0.01"
    ask = events(tmp_path, "open")[0]["ask"]
    assert float(o[5]) == pytest.approx(ask - 5 * 0.16, abs=0.002)       # SL 5 spreads below the ask
    assert o[6] == "0.000"                                               # no TP: time exit
    now_s = clk.now().timestamp()
    assert o[7] == int(now_s) + 1                                         # order valid ~1 s
    assert o[8] == o[7] + 1 + 1 + 1                                      # latest fill + hold 1 s + grace 1 s
    assert not ex.of("close")
    clk.t += 0.9
    sc.step()
    assert not ex.of("close")                                            # not before 1 s
    clk.t += 0.1
    sc.step()
    assert ex.of("close") == [("close", ex.of("close")[0][1], 777)]
    rec = events(tmp_path, "close")[0]
    assert rec["held_ms"] == 1000 and rec["pnl_usd"] == pytest.approx((2626.0 - 2626.1) * 100 * 0.01)
    assert sc.trade is None and sc.risk.state.trades_today == 1


def test_cooldown_after_each_trade(tmp_path):
    sc, br, ex, clk = make(tmp_path)
    br.mid = rising
    run_until_open(sc, clk, ex)
    clk.t += 1.0
    sc.step()                                                            # closes
    assert sc.trade is None
    run_for(sc, clk, 4.5)
    assert len(ex.of("open")) == 1                                       # cooldown 5 s
    run_for(sc, clk, 2)
    assert len(ex.of("open")) == 2


def test_position_already_closed_by_mt5_is_accepted(tmp_path):
    sc, br, ex, clk = make(tmp_path)
    br.mid = rising
    ex.on_open = lambda p: br.pos.append({"ticket": 777, "symbol": "XAUUSDm", "volume": 0.01, "magic": MAGIC,
                                          "price_open": 2626.1, "comment": f"b:{p[1]}:{p[8]}"})
    ex.close_result = {"ok": False, "error": "no such position"}
    run_until_open(sc, clk, ex)
    clk.t += 0.3
    sc.step()                                                            # seen in MT5 ...
    br.pos = []                                                          # ... then its stop-loss was hit
    clk.t += 0.7
    sc.step()
    assert sc.trade is None and events(tmp_path, "closed_by_mt5")[0]["pnl_usd"] is None


def test_failing_close_stops_new_entries_until_mt5_is_flat(tmp_path):
    sc, br, ex, clk = make(tmp_path)
    br.mid = rising
    ex.close_result = {"ok": False, "error": "retcode 10018 Market closed"}
    run_until_open(sc, clk, ex)
    br.pos = [{"ticket": 777, "symbol": "XAUUSDm", "volume": 0.01, "price_open": 2626.1, "magic": MAGIC,
               "comment": "b:" + ex.of("open")[0][1] + ":1736953213"}]
    run_for(sc, clk, 4)                                                  # 1 s hold + retries every 0.5 s
    assert len(events(tmp_path, "close_failed")) == 5 and sc.trade is None and sc.halted
    run_for(sc, clk, 10)
    assert len(ex.of("open")) == 1                                       # halted: no new trades
    assert len(ex.of("close")) > 5                                       # stray position: still closing
    br.pos = []                                                          # EA deadline closed it
    ex.close_result = {"ok": True, "result": "closed at 2626.000"}
    run_for(sc, clk, 8)
    assert not sc.halted and events(tmp_path, "resumed") and len(ex.of("open")) >= 2


def test_stale_quotes_block_entries(tmp_path):
    sc, br, ex, clk = make(tmp_path)
    br.mid = rising
    run_for(sc, clk, 9)
    br.frozen = True                                                     # no new ticks
    run_for(sc, clk, 10)
    assert not ex.of("open") and sc.skips["stale_quote"] > 0


@pytest.mark.parametrize("start,reason", [
    ("2025-01-18 15:00:00", "weekend"),                                   # Saturday
    ("2025-01-15 21:44:30", "near_rollover"),                             # rollover 22:00 UTC, flat 21:45
    ("2025-01-15 22:05:00", "after_rollover"),
])
def test_no_entries_at_weekends_or_around_the_rollover(tmp_path, start, reason):
    sc, br, ex, clk = make(tmp_path, clk=Clk(start))
    br.mid = rising
    run_for(sc, clk, 15)
    assert not ex.of("open") and sc.skips[reason] > 0


def test_spread_spike_is_rejected(tmp_path):
    sc, br, ex, clk = make(tmp_path)
    run_for(sc, clk, 11)
    br.spread = 0.6                                                      # > 3 x median 0.16
    br.mid = lambda t: 2625.0 + (2.0 if t > 1011 else 0.0)               # move 2.0 >= 2 x 0.6
    run_for(sc, clk, 2)
    assert not ex.of("open") and events(tmp_path, "signal_rejected")[0]["reason"] == "spread"


def test_volume_never_exceeds_risk_per_trade(tmp_path):
    sc, br, ex, clk = make(tmp_path, equity=100.0)                       # 0.5% = $0.50 < $0.80 stop on 0.01
    br.mid = rising
    run_for(sc, clk, 12)
    assert not ex.of("open") and events(tmp_path, "signal_rejected")[0]["reason"] == "volume_below_min"


def test_max_trades_per_day(tmp_path):
    sc, br, ex, clk = make(tmp_path, max_trades_per_day=1)
    br.mid = rising
    run_for(sc, clk, 30)
    assert len(ex.of("open")) == 1
    assert events(tmp_path, "signal_rejected")[-1]["reason"] == "max_trades_per_day"


def test_daily_limit_closes_scalper_positions_and_blocks(tmp_path):
    sc, br, ex, clk = make(tmp_path)
    run_for(sc, clk, 1)
    br.equity = 489.0                                                    # -2.2% today
    br.pos = [{"ticket": 5, "symbol": "XAUUSDm", "volume": 0.01, "price_open": 2625, "magic": MAGIC,
               "comment": "b:s0123456789abcd:1736953213"}]
    br.mid = rising
    run_for(sc, clk, 15)
    assert ("close", ex.of("close")[0][1], 5) in ex.sent and not ex.of("open")
    assert events(tmp_path, "daily_limit") and sc.risk.state.day_blocked


def test_kill_switch_persists_across_restarts(tmp_path):
    sc, br, ex, clk = make(tmp_path)
    run_for(sc, clk, 1)
    br.pos = [{"ticket": 5, "symbol": "XAUUSDm", "volume": 0.01, "price_open": 2625, "magic": MAGIC,
               "comment": "b:s0123456789abcd:1736953213"},
              {"ticket": 6, "symbol": "XAUUSDm", "volume": 0.01, "price_open": 2625, "magic": MAGIC,
               "comment": "b:0a1b2c3d4e5f6789:1736953213"}]                # the gold trader's: untouched
    br.equity = 440.0                                                    # -12% from peak
    clk.t += 3
    sc.step()
    assert sc.risk.state.killed and [p[2] for p in ex.of("close")] == [5] and not ex.of("closeall")
    sc.close()
    st = RiskState.load(tmp_path / "risk.json")
    assert st.killed
    sc2, *_ = make(tmp_path)
    assert sc2.risk.state.killed


def test_run_stops_with_code_3_when_the_kill_switch_trips(tmp_path):
    sc, br, ex, clk = make(tmp_path)
    br.equity = 440.0
    sc.risk.state.peak_equity = 500.0
    assert sc.run(minutes=1, sleep=lambda s: setattr(clk, "t", clk.t + max(s, 0.05))) == 3


def test_stray_scalper_position_is_closed_but_other_bot_positions_are_not(tmp_path):
    sc, br, ex, clk = make(tmp_path)
    br.pos = [{"ticket": 5, "symbol": "XAUUSDm", "volume": 0.01, "price_open": 2625, "magic": MAGIC,
               "comment": "b:s0123456789abcd:1736953213"},
              {"ticket": 6, "symbol": "XAUUSDm", "volume": 0.01, "price_open": 2625, "magic": MAGIC,
               "comment": "b:0a1b2c3d4e5f6789:1736953213"}]                # the ORB trader's
    run_for(sc, clk, 1)
    assert [p[2] for p in ex.of("close")] == [5]
    assert sc.n_open_symbol == 2                                          # the ORB position blocks entries
    br.mid = rising
    run_for(sc, clk, 15)
    assert not ex.of("open")


def test_dry_run_sends_nothing_and_logs_paper_pnl(tmp_path):
    sc, br, ex, clk = make(tmp_path, dry_run=True)
    br.mid = rising
    run_for(sc, clk, 13.5)
    assert ex.sent == []
    rec = events(tmp_path, "paper_close", dry=True)[0]
    assert rec["pnl_usd"] == pytest.approx((0.1 * 1.0 - 0.16) * 100 * 0.01, abs=0.01)   # +0.1 move - spread
    assert not (tmp_path / "risk.json").exists()                          # paper state kept apart


def test_run_for_n_minutes_closes_the_last_trade_before_exiting(tmp_path):
    sc, br, ex, clk = make(tmp_path)
    br.mid = rising
    assert sc.run(minutes=0.2, sleep=lambda s: setattr(clk, "t", clk.t + max(s, 0.05))) == 0
    assert sc.trade is None and len(ex.of("close")) == len(ex.of("open")) >= 1
    assert events(tmp_path, "stop")[0]["reason"] == "time up"


def test_second_scalper_on_same_state_refuses_to_start(tmp_path):
    first = make(tmp_path)                                               # keep it alive: it holds the lock
    with pytest.raises(SystemExit, match="already running"):
        make(tmp_path)
    first[0].close()


# ---------------------------------------------------------------- review fixes (Codex, Copilot) + 24/7 symbols
ALL_DAY = {d: [["00:00", "24:00"]] for d in ("mon", "tue", "wed", "thu", "fri", "sat", "sun")}
BTC = {**GOLD, "contract_size": 1.0, "digits": 2, "point": 0.01, "margin_currency": "BTC",
       "description": "Bitcoin vs US Dollar", "trade_sessions_server_time": ALL_DAY}
WEEKDAYS = {**ALL_DAY, "sat": [], "sun": []}


def test_close_uses_the_position_ticket_found_by_its_comment(tmp_path):
    sc, br, ex, clk = make(tmp_path)
    br.mid = rising
    ex.on_open = lambda parts: br.pos.append({"ticket": 888, "symbol": "XAUUSDm", "volume": 0.01, "magic": MAGIC,
                                              "price_open": 2626.1, "comment": f"b:{parts[1]}:{parts[8]}"})
    run_until_open(sc, clk, ex)
    clk.t += 0.05
    sc.step()                                                            # looked up during the hold
    assert sc.trade.ticket == 888 and not ex.of("close")
    clk.t += 0.95
    sc.step()
    assert [p[2] for p in ex.of("close")] == [888]
    assert events(tmp_path, "ticket_corrected")[0]["position"] == 888


def test_unanswered_open_is_counted_halts_entries_and_a_late_fill_is_closed(tmp_path):
    sc, br, ex, clk = make(tmp_path)
    br.mid = rising
    ex.open_result = {"ok": False, "error": "no answer to 'open' within 10s: BridgeEA is running"}
    run_until_open(sc, clk, ex)
    assert sc.halted and sc.risk.state.trades_today == 1                 # counted: it may have filled
    sid = ex.of("open")[0][1]
    br.pos = [{"ticket": 901, "symbol": "XAUUSDm", "volume": 0.01, "price_open": 2626.1, "magic": MAGIC,
               "comment": f"b:{sid}:1736953213"}]                         # the late fill shows up
    run_for(sc, clk, 3)
    assert 901 in [p[2] for p in ex.of("close")] and len(ex.of("open")) == 1
    br.pos = []
    ex.open_result = None
    run_for(sc, clk, 12)
    assert events(tmp_path, "resumed") and len(ex.of("open")) >= 2


def test_a_rejected_open_is_counted_and_pauses_entries_until_mt5_is_flat(tmp_path):
    sc, br, ex, clk = make(tmp_path)
    br.mid = rising
    ex.open_result = {"ok": False, "error": "symbol not allowed: XAUUSDm"}
    run_until_open(sc, clk, ex)
    assert sc.halted and sc.risk.state.trades_today == 1                 # never refunded: it may have filled
    run_for(sc, clk, 12)
    assert events(tmp_path, "resumed")                                   # MT5 flat after the deadline


def test_an_ea_that_rejects_everything_stops_at_the_daily_cap(tmp_path):
    sc, br, ex, clk = make(tmp_path, max_trades_per_day=3)
    br.mid = rising
    ex.open_result = {"ok": False, "error": "symbol not allowed: XAUUSDm"}
    run_for(sc, clk, 90)
    assert len(ex.of("open")) == 3 and sc.risk.state.trades_today == 3


def test_equity_is_refreshed_right_before_each_order(tmp_path):
    sc, br, ex, clk = make(tmp_path)
    run_for(sc, clk, 8)                                                  # past the startup pause
    assert not sc.halted
    sc.next_check = clk.t + 10_000                                       # no more periodic checks
    br.equity = 489.0                                                    # -2.2%: only the pre-order refresh sees it
    br.mid = rising
    run_for(sc, clk, 15)
    assert not ex.of("open") and events(tmp_path, "daily_limit")
    assert events(tmp_path, "signal_rejected")[0]["reason"] == "daily_limit"


def test_risk_checks_keep_running_while_a_close_is_retried(tmp_path):
    sc, br, ex, clk = make(tmp_path)
    br.mid = rising
    ex.close_result = {"ok": False, "error": "retcode 10018 Market closed"}
    run_until_open(sc, clk, ex)
    br.pos = [{"ticket": 777, "symbol": "XAUUSDm", "volume": 0.01, "price_open": 2626.1, "magic": MAGIC,
               "comment": "b:" + ex.of("open")[0][1] + ":1736953213"}]
    n_before = len(ex.of("close"))
    br.equity = 440.0                                                    # -12% while the close keeps failing
    run_for(sc, clk, 3)
    assert sc.risk.state.killed and events(tmp_path, "close_position")[0]["reason"] == "kill switch"
    assert len(ex.of("close")) > n_before and not ex.of("closeall")


def test_bitcoin_trades_at_weekends_and_around_the_rollover(tmp_path):
    sc, br, ex, clk = make(tmp_path, clk=Clk("2025-01-18 22:05:00"), spec=BTC, symbol="BTCUSDm")   # Saturday
    assert sc.always_open
    br.mid = lambda t: 95_000.0 + 20.0 * (t - 1000.0)                     # 100 per 5 s >= 2 x spread
    br.spread = 6.4
    run_until_open(sc, clk, ex)
    o = ex.of("open")[0]
    assert o[2] == "BTCUSDm" and o[4] == "0.01" and float(o[5]) == pytest.approx(95_000 + 20 * (clk.t - 1000)
                                                                                 + 3.2 - 5 * 6.4, abs=25)


def test_weekday_symbol_with_broker_sessions_still_pauses_at_weekends(tmp_path):
    sc, br, ex, clk = make(tmp_path, clk=Clk("2025-01-18 15:00:00"), spec={**GOLD, "trade_sessions_server_time": WEEKDAYS})
    assert not sc.always_open
    br.mid = rising
    run_for(sc, clk, 15)
    assert not ex.of("open") and sc.skips["weekend"] > 0


def test_position_ticket_is_looked_up_again_until_it_appears(tmp_path):
    sc, br, ex, clk = make(tmp_path)
    br.mid = rising
    pos = {"ticket": 888, "symbol": "XAUUSDm", "volume": 0.01, "magic": MAGIC, "price_open": 2626.1}
    ex.on_open = lambda parts: pos.update(comment=f"b:{parts[1]}:{parts[8]}")
    run_until_open(sc, clk, ex)                                           # not visible in MT5 yet
    clk.t += 0.25
    sc.step()
    assert not sc.trade.confirmed
    br.pos = [pos]                                                       # appears on a later lookup
    clk.t += 0.25
    sc.step()
    assert sc.trade.confirmed and sc.trade.ticket == 888
    clk.t += 0.5
    sc.step()
    assert [p[2] for p in ex.of("close")] == [888]


def test_no_such_position_with_the_order_ticket_retries_with_the_position_ticket(tmp_path):
    sc, br, ex, clk = make(tmp_path)
    br.mid = rising
    run_until_open(sc, clk, ex)
    sid = ex.of("open")[0][1]
    clk.t += 0.8                                                         # lookups found nothing: gives up
    sc.step()
    assert sc.trade.confirmed and sc.trade.ticket == 777
    br.pos = [{"ticket": 888, "symbol": "XAUUSDm", "volume": 0.01, "magic": MAGIC, "price_open": 2626.1,
               "comment": f"b:{sid}:1736953213"}]
    ex.close_result = {"ok": False, "error": "no such position"}
    clk.t += 0.2
    sc.step()                                                            # close 777 -> no such position
    assert sc.trade is not None and sc.trade.ticket == 888
    ex.close_result = {"ok": True, "result": "closed at 2626.000"}
    sc.step()
    assert [p[2] for p in ex.of("close")] == [777, 888] and sc.trade is None


# ---------------------------------------------------------------- the real run() loop with MT5 delays
# The tests above call step() by hand and missed that run() slept through the hold (2026-11-28).
class SlowMT5:
    """Stub MT5 whose requests take time; every fill shows up as position 888 (order ticket 777)."""

    def __init__(self, sc, br, ex, clk):
        self.sc, self.br, self.clk = sc, br, clk
        ex.br = None                                                      # this stub removes positions itself
        self.fill = self.close_sent = None
        self.lookups, self.hang, self.crash = [], False, False
        self._send, self._positions = ex.send, br.positions
        ex.send, br.positions, br.timeout = self.send, self.positions, 10.0

    def send(self, *p):
        self.clk.t += 0.05
        if p[0] == "close" and self.close_sent is None:
            self.close_sent = self.clk.t
        res = self._send(*p)
        if p[0] == "close" and p[2] not in [q["ticket"] for q in self.br.pos]:
            res = {"ok": False, "error": "no such position"}              # like ExecutorEA: wrong ticket
        self.clk.t += 0.20
        if p[0] == "open" and self.fill is None:
            self.fill = self.clk.t
            self.br.pos = [{"ticket": 888, "symbol": "XAUUSDm", "volume": 0.01, "magic": MAGIC,
                            "price_open": 2626.1, "comment": f"b:{p[1]}:{p[8]}"}]
        if p[0] == "close" and res.get("ok"):
            self.br.pos = []
        return res

    def positions(self):
        if self.fill is not None and self.close_sent is None:
            self.lookups.append(self.clk.t - self.fill)
            if self.crash:
                raise ValueError("unexpected data")
            if self.hang:
                self.clk.t += self.br.timeout
                raise BridgeError("no answer to 'positions'")
        self.clk.t += 0.20
        return self._positions()

    def run(self, minutes=0.25):
        return self.sc.run(minutes=minutes, sleep=lambda s: setattr(self.clk, "t", self.clk.t + max(s, 0.01)))

    @property
    def held(self):
        return self.close_sent - self.fill


def slow(tmp_path, **kw):
    sc, br, ex, clk = make(tmp_path, **kw)
    br.mid = rising
    return sc, br, ex, SlowMT5(sc, br, ex, clk)


def test_run_looks_up_the_ticket_during_the_hold_and_closes_on_time(tmp_path):
    sc, br, ex, mt5 = slow(tmp_path)
    mt5.run()
    assert mt5.lookups[0] < 0.2                                           # right after the fill, not at the end
    assert mt5.held == pytest.approx(1.05, abs=0.06)
    assert ex.of("close")[0][2] == 888


def test_run_closes_on_time_even_if_bridge_ea_hangs(tmp_path):
    sc, br, ex, mt5 = slow(tmp_path)
    mt5.hang = True
    mt5.run()
    assert mt5.held == pytest.approx(1.05, abs=0.15) and br.timeout == 10.0   # client timeout restored
    tickets = [c[2] for c in ex.of("close")]
    assert tickets[:2] == [777, 888]                                      # wrong ticket refused, then found
    assert sc.trade is None and not events(tmp_path, "closed_by_mt5")


@pytest.mark.parametrize("error", ["unreadable answer from BridgeEA: b'{'",
                                   "order rejected: Request canceled by timeout",
                                   "duplicate id: already processed",    # EA re-read its own request
                                   # a second ExecutorEA can overwrite a fill's answer with any of these:
                                   "cannot persist signal id (exec\\done.txt): refused",
                                   "max open positions reached", "expired signal", "deadline already passed",
                                   "Algo Trading is disabled in MT5", "symbol not allowed: XAUUSDm",
                                   "stop-loss must be below bid (minus stops level)", "volume above InpMaxLots",
                                   "REFUSED: equity backstop tripped",
                                   "no answer to 'open' within 10s: BridgeEA is running"])
def test_every_failed_open_is_counted_and_pauses_entries(tmp_path, error):
    sc, br, ex, mt5 = slow(tmp_path)
    ex.open_result = {"ok": False, "error": error}
    mt5.run(minutes=0.2)
    assert events(tmp_path, "halted") and len(ex.of("open")) == 1
    assert RiskState.load(tmp_path / "risk.json").trades_today == 1       # it did fill: never refunded
    assert ex.of("close")[0][2] == 888                                    # and is closed as a stray


def test_crash_during_the_hold_still_closes_the_trade(tmp_path):
    sc, br, ex, mt5 = slow(tmp_path)
    mt5.crash = True
    with pytest.raises(ValueError):
        mt5.run()
    assert ex.of("close") and sc.trade is None and br.pos == []           # really closed at "MT5"
    assert events(tmp_path, "error") and events(tmp_path, "stop")[0]["reason"].startswith("crash")


def test_kill_switch_state_is_on_disk_even_if_closing_fails(tmp_path):
    sc, br, ex, clk = make(tmp_path)
    run_for(sc, clk, 1)
    br.equity = 440.0

    def broken():
        raise BridgeError("no answer to 'positions'")
    br.positions = broken
    with pytest.raises(BridgeError):
        sc.check()
    assert RiskState.load(tmp_path / "risk.json").killed


def ready_heartbeat(tmp_path, age=0.0, **heartbeat):
    import os
    hb = tmp_path / "exec" / "heartbeat.json"
    hb.parent.mkdir()
    hb.write_text(json.dumps({"demo": True, "algo_trading": True, "protocol": 2, **heartbeat}))
    t = hb.stat().st_mtime - age
    os.utime(hb, (t, t))


def live_main(monkeypatch, tmp_path, age=0.0, **heartbeat):
    """scalper.main() with the real ExecClient on a heartbeat file, and no MT5 behind it."""
    ready_heartbeat(tmp_path, age, **heartbeat)
    real = scalper_mod.ExecClient
    monkeypatch.setattr(scalper_mod, "ExecClient", lambda timeout: real(tmp_path, timeout))
    monkeypatch.setattr(scalper_mod, "MT5Bridge", lambda timeout: None)
    monkeypatch.setattr(scalper_mod, "STATE_DIR", tmp_path / "state" / "scalper")

    def started(*a, **k):
        raise RuntimeError("STARTED")
    monkeypatch.setattr(scalper_mod, "Scalper", started)
    return scalper_mod.main([])


@pytest.mark.parametrize("kw", [{"age": 60.0}, {"protocol": 1}, {"protocol": None}, {"demo": False}, {"algo_trading": False}])
def test_main_refuses_a_stale_old_or_unsafe_executor(monkeypatch, capsys, tmp_path, kw):
    assert live_main(monkeypatch, tmp_path, **kw) == 2 and "not ready" in capsys.readouterr().err


def test_main_starts_only_when_the_executor_is_ready(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match="STARTED"):
        live_main(monkeypatch, tmp_path)


def test_main_refuses_while_another_program_may_open_orders(monkeypatch, capsys, tmp_path):
    from bot.live.trader import ExecClient
    holder = ExecClient(tmp_path)
    assert holder.acquire_orders()
    import bot.live.scalper as scalper_mod
    monkeypatch.setattr(scalper_mod.ExecClient, "not_ready", lambda self: None)
    real = scalper_mod.ExecClient
    monkeypatch.setattr(scalper_mod, "ExecClient", lambda timeout: real(tmp_path, timeout))
    monkeypatch.setattr(scalper_mod, "MT5Bridge", lambda timeout: None)
    monkeypatch.setattr(scalper_mod, "STATE_DIR", tmp_path / "state" / "scalper")
    assert scalper_mod.main([]) == 2 and "another program" in capsys.readouterr().err
    holder.release_orders()


def test_main_refuses_while_the_trader_has_an_unresolved_order(monkeypatch, capsys, tmp_path):
    from bot.live.open_ledger import OpenLedger
    (tmp_path / "state").mkdir()
    OpenLedger(tmp_path / "state").begin("abc", "XAUUSDm", 1.0, 0.0)
    assert live_main(monkeypatch, tmp_path) == 2 and "outcome is not known" in capsys.readouterr().err


def test_failed_lookup_is_not_proof_that_the_position_is_gone(tmp_path):
    """Codex third review: close -> "no such position" (wrong ticket) and the lookup itself fails."""
    sc, br, ex, clk = make(tmp_path)
    br.mid = rising
    run_until_open(sc, clk, ex)
    sid, real = ex.of("open")[0][1], br.positions

    def broken():
        raise BridgeError("no answer to 'positions'")
    br.positions = broken
    ex.close_result = {"ok": False, "error": "no such position"}
    clk.t += 1.0
    sc.step()
    assert sc.trade is not None and sc.trade.failures == 1               # unknown: keep trying
    assert not events(tmp_path, "closed_by_mt5")
    br.positions = real
    br.pos = [{"ticket": 888, "symbol": "XAUUSDm", "volume": 0.01, "magic": MAGIC, "price_open": 2626.1,
               "comment": f"b:{sid}:1736953213"}]
    clk.t += 0.5
    sc.step()                                                            # 777 refused again, 888 found
    ex.close_result = {"ok": True, "result": "closed at 2626.000"}
    sc.step()
    assert sc.trade is None and ex.of("close")[-1][2] == 888


def test_lookups_that_keep_failing_end_in_a_halt_not_in_an_assumed_close(tmp_path):
    sc, br, ex, clk = make(tmp_path)
    br.mid = rising
    run_until_open(sc, clk, ex)
    sc.next_check = clk.t + 1000                                         # isolate the close path

    def broken():
        raise BridgeError("no answer to 'positions'")
    br.positions = broken
    ex.close_result = {"ok": False, "error": "no such position"}
    clk.t += 1.0
    for _ in range(5):
        sc.step()
        clk.t += 0.5
    assert sc.halted and sc.trade is None and not events(tmp_path, "closed_by_mt5")


def test_close_on_exit_waits_between_failed_attempts(tmp_path):
    """Codex fourth review: three back-to-back retries cannot outlast a short BridgeEA/ExecutorEA hiccup."""
    sc, br, ex, clk = make(tmp_path)
    br.mid = rising
    run_until_open(sc, clk, ex)
    t0, real_send = clk.t, ex.send

    def send(*p):
        if p[0] == "close" and clk.t < t0 + 1.2:                          # ExecutorEA busy for 1.2 s
            ex.sent.append(p)
            return {"ok": False, "error": "no answer to 'close'"}
        return real_send(*p)
    ex.send = send
    sc._close_on_exit(lambda s: setattr(clk, "t", clk.t + s))
    assert sc.trade is None and events(tmp_path, "close") and len(ex.of("close")) == 4


def test_close_answered_duplicate_id_is_verified_not_believed(tmp_path):
    """If ExecutorEA cannot delete a request file it re-reads it and overwrites the good answer with
    "bad or duplicate id" (lead session, 2026-11-28): the close may have worked."""
    sc, br, ex, clk = make(tmp_path)
    br.mid = rising
    run_until_open(sc, clk, ex)
    sc.trade.seen = True                                                 # MT5 had shown the position
    ex.close_result = {"ok": False, "error": "bad or duplicate id"}      # it did close
    clk.t += 1.0
    sc.step()
    assert sc.trade is not None and sc.trade.failures == 1
    ex.close_result = {"ok": False, "error": "no such position"}
    clk.t += 0.5
    sc.step()
    assert sc.trade is None and events(tmp_path, "closed_by_mt5") and len(ex.of("close")) == 2


def test_two_executors_filling_the_same_open_leave_nothing_open(tmp_path):
    """Two ExecutorEA instances can both fill one request: one fill is tracked, the other is a stray."""
    sc, br, ex, clk = make(tmp_path)
    br.mid = rising

    def both_fill(p):
        br.pos += [{"ticket": t, "symbol": "XAUUSDm", "volume": 0.01, "magic": MAGIC, "price_open": 2626.1,
                    "comment": f"b:{p[1]}:{p[8]}"} for t in (888, 889)]
    real_send = ex.send

    def send(*p):
        res = real_send(*p)
        if p[0] == "close":
            br.pos = [q for q in br.pos if q["ticket"] != p[2]]
        return res
    ex.on_open, ex.send = both_fill, send
    run_until_open(sc, clk, ex)
    ex.on_open = None
    br.mid = lambda t: 2626.0                                            # no further signals
    run_for(sc, clk, 4)
    assert br.pos == [] and sorted(c[2] for c in ex.of("close")) == [888, 889]


@pytest.mark.parametrize("new_hold", [60, 1])
def test_restart_waits_out_an_open_that_an_earlier_process_may_have_sent(tmp_path, new_hold):
    """Copilot: the halt after an unclear open is only in memory. A restart, even one with a shorter
    --hold (Codex + Copilot), must not enter before the old open's EA deadline."""
    cfg = dict(warmup_s=0, lookback_s=1, k_spread=0.1)
    sc, br, ex, clk = make(tmp_path, hold_s=60, **cfg)
    br.mid = rising
    ex.open_result = {"ok": False, "error": "no answer to 'open' within 10s"}
    run_until_open(sc, clk, ex)
    deadline = ex.of("open")[0][8]
    sc.close()                                                           # the process dies here
    sc2, br2, ex2, _ = make(tmp_path, clk=clk, startup_pause=True, hold_s=new_hold, **cfg)
    br2.mid = rising
    assert sc2.halted and sc2.risk.state.trades_today == 1
    run_until_open(sc2, clk, ex2, max_s=120)
    assert clk.now().timestamp() > deadline


def test_startup_pause_is_not_lifted_while_an_old_position_is_still_open(tmp_path):
    sc, br, ex, clk = make(tmp_path, startup_pause=True)
    br.mid = rising
    br.pos = [{"ticket": 5, "symbol": "XAUUSDm", "volume": 0.01, "price_open": 2625, "magic": MAGIC,
               "comment": "b:s0123456789abcd:1736953213"}]
    ex.close_result = {"ok": False, "error": "retcode 10018 Market closed"}
    run_for(sc, clk, 100)
    assert sc.halted and not ex.of("open") and ex.of("close")            # keeps trying to close it
