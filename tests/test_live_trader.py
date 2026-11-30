"""Live trader logic against stub bridge/executor objects (no MT5 needed)."""

import json

import numpy as np
import pandas as pd
import pytest

from bot.config import load_settings
from bot.live.trader import MAGIC, LiveTrader, bars_from_mt5, signal_id
from bot.risk.engine import RiskState
from bot.strategies.base import Signal, Strategy


def T(s):
    return pd.Timestamp(s, tz="UTC")


GOLD_SPEC = {"contract_size": 100.0, "digits": 3, "point": 0.001, "volume_min": 0.01, "volume_step": 0.01,
             "volume_max": 200.0, "profit_currency": "USD", "margin_currency": "USD", "description": "Gold"}


class StubBridge:
    def __init__(self, equity=10_000.0, mode="ACCOUNT_TRADE_MODE_DEMO", bars=None):
        self.equity, self.mode, self.bars, self.pos = equity, mode, bars or [], []

    def account(self):
        return {"trade_mode": self.mode, "currency": "USD", "equity": self.equity, "server": "DEMO-SERVER"}

    def ping(self):
        return {"server_gmt_offset_minutes": 0}

    def spec(self, sym):
        return GOLD_SPEC

    def positions(self):
        return {"positions": self.pos}

    def orders(self):
        return {"orders": getattr(self, "pending", [])}

    def quote(self, sym):
        return {"bid": 2625.179, "ask": 2625.339}

    def rates(self, sym, tf, count):
        return {"bars": self.bars}


class StubExec:
    def __init__(self):
        self.sent = []

    def send(self, *parts):
        self.sent.append(parts)
        if parts[0] == "open":
            return {"ok": True, "fill_price": 2625.349, "send_ms": 85.0, "order": 1}
        return {"ok": True, "closed": 1}


class OneSignal(Strategy):
    name, timeframe = "one", "5min"

    def __init__(self, side=1):
        super().__init__(symbols=["XAUUSDm"])
        self.side = side

    def generate(self, bars):
        b = bars["XAUUSDm"]
        last = b["close_time"].iloc[-1]
        sl = 2620.0 if self.side == 1 else 2630.0
        return [Signal("XAUUSDm", self.side, last, sl, tp_r=1.0, tag="t")]


def mt5_bars(start="2025-01-15 14:00", n=12):
    t = pd.date_range(start, periods=n, freq="5min")
    return [[ts.strftime("%Y.%m.%d %H:%M:%S"), 2625.0, 2626.0, 2624.0, 2625.2, 100, 160] for ts in t]


def make(tmp_path, clock, side=1, **kw):
    br = StubBridge(bars=mt5_bars(), **kw)
    ex = StubExec()
    lt = LiveTrader(OneSignal(side), ["XAUUSDm"], load_settings(), br, ex, state_dir=tmp_path, clock=lambda: clock)
    return lt, br, ex


def test_refuses_a_real_account(tmp_path):
    with pytest.raises(SystemExit, match="REFUSING"):
        make(tmp_path, T("2025-01-15 15:00:05"), mode="ACCOUNT_TRADE_MODE_REAL")


def test_mt5_bars_convert_to_backtest_format():
    b = bars_from_mt5({"bars": mt5_bars(n=2)}, offset_min=120, point=0.001)
    assert b.index[0] == T("2025-01-15 12:00")              # server 14:00 at GMT+2 -> 12:00 UTC
    assert (b["close_time"] - b.index == pd.Timedelta("5min")).all()
    assert b["ask_close"].iloc[0] == pytest.approx(2625.2 + 0.160)


def test_fresh_signal_is_sized_and_sent_once(tmp_path):
    # last bar opens 14:55 -> closes 15:00; now 15:00:05
    lt, br, ex = make(tmp_path, T("2025-01-15 15:00:05"))
    lt.step()
    opens = [s for s in ex.sent if s[0] == "open"]
    assert len(opens) == 1
    _, sid, sym, side, vol, sl, tp, expiry, deadline = opens[0]
    # entry ask 2625.339, SL 2620 -> risk 5.339 -> 0.09 lots; TP = entry + 5.339
    assert (sym, side, vol, sl, tp) == ("XAUUSDm", "buy", "0.09", "2620.000", "2630.678")
    assert int(deadline) == int(T("2025-01-15 21:45").timestamp())     # flat deadline (winter)
    log = [json.loads(l) for l in (tmp_path / "live_log.jsonl").read_text().splitlines()]
    opened = [r for r in log if r["event"] == "open"][0]
    assert opened["slippage_points"] == pytest.approx(10.0)            # 2625.349 vs 2625.339
    # same bar again: nothing new is sent
    lt.last_bar_close.clear()
    lt.step()
    assert len([s for s in ex.sent if s[0] == "open"]) == 1


def test_stale_signal_is_ignored(tmp_path):
    lt, br, ex = make(tmp_path, T("2025-01-15 15:05:00"))   # bar closed 5 min ago
    lt.step()
    assert not [s for s in ex.sent if s[0] == "open"]


def test_dry_run_sends_nothing(tmp_path):
    lt, br, ex = make(tmp_path, T("2025-01-15 15:00:05"))
    lt.dry_run = True
    lt.step()
    assert ex.sent == []
    assert "would_open" in (tmp_path / "live_log.jsonl").read_text()


def test_daily_limit_closes_everything_and_blocks(tmp_path):
    lt, br, ex = make(tmp_path, T("2025-01-15 15:00:05"))
    lt.check_equity()                       # day starts at 10,000
    br.equity = 9_790.0                     # -2.1 %
    lt.step()
    assert ex.sent[0][0] == "closeall"
    assert not [s for s in ex.sent if s[0] == "open"]
    assert "daily_limit" in (tmp_path / "live_log.jsonl").read_text()


def test_kill_switch_persists_across_restarts(tmp_path):
    lt, br, ex = make(tmp_path, T("2025-01-15 15:00:05"))
    br.equity = 8_900.0                     # -11 % from peak
    lt.check_equity()
    assert RiskState.load(tmp_path / "risk_live.json").killed
    lt.close()                              # restart = the first process has exited
    lt2 = LiveTrader(OneSignal(), ["XAUUSDm"], load_settings(), br, StubExec(), state_dir=tmp_path,
                     clock=lambda: T("2025-01-16 15:00:05"))
    assert lt2.risk.state.killed


def test_existing_bot_position_blocks_a_second_one(tmp_path):
    lt, br, ex = make(tmp_path, T("2025-01-15 15:00:05"))
    br.pos = [{"symbol": "XAUUSDm", "magic": MAGIC, "volume": 0.09, "price_open": 2620.0}]
    lt.step()
    assert not [s for s in ex.sent if s[0] == "open"]
    assert "max_open_per_symbol" in (tmp_path / "live_log.jsonl").read_text()


def test_signal_ids_are_stable_and_short():
    s = Signal("XAUUSDm", 1, T("2025-01-15 15:00"), 2620.0, tag="x")
    assert signal_id(s) == signal_id(Signal("XAUUSDm", 1, T("2025-01-15 15:00"), 2620.0, tag="x"))
    assert len(signal_id(s)) == 16 and signal_id(s).isalnum()


# ---------------------------------------------------------------- Copilot review (2026-11-24) regressions

def test_second_trader_on_same_state_refuses_to_start(tmp_path):
    lt, br, ex = make(tmp_path, T("2025-01-15 15:00:05"))
    with pytest.raises(SystemExit, match="already running"):
        LiveTrader(OneSignal(), ["XAUUSDm"], load_settings(), br, StubExec(), state_dir=tmp_path,
                   clock=lambda: T("2025-01-15 15:00:05"))
    lt.close()
    lt2 = LiveTrader(OneSignal(), ["XAUUSDm"], load_settings(), br, StubExec(), state_dir=tmp_path,
                     clock=lambda: T("2025-01-15 15:00:05"))      # lock released -> fine
    lt2.close()


def test_equity_is_rechecked_right_before_sending(tmp_path):
    lt, br, ex = make(tmp_path, T("2025-01-15 15:00:05"))
    lt.check_equity()                                   # day start 10,000
    calls = {"n": 0}
    real_account = br.account

    def account_dropping():
        calls["n"] += 1
        acct = real_account()
        if calls["n"] >= 2:                              # first check in step() fine, then -2.5 %
            acct["equity"] = 9_750.0
        return acct
    br.account = account_dropping
    lt.step()
    assert not [s for s in ex.sent if s[0] == "open"]
    assert [s for s in ex.sent if s[0] == "closeall"]


# ---------------------------------------------------------------- Codex review (2026-11-24) regressions

def test_contract_open_request_matches_executor_ea_parser():
    """The bug Codex caught: Python sent 9 tokens, the EA expected 10. Read the EA source."""
    import re
    from pathlib import Path
    from bot.config import load_symbols
    from bot.live import trader
    src = (Path(trader.ROOT) / "mql5" / "ExecutorEA.mq5").read_text()
    ea_tokens = int(re.search(r"#define OPEN_TOKENS (\d+)", src).group(1))
    assert "n != OPEN_TOKENS" in src
    parts = trader.open_request("abc123", "XAUUSDm", 1, 0.09, 2620.0, 2630.678, 1, 2,
                                load_symbols()["XAUUSDm"])
    assert len(parts) == ea_tokens == trader.OPEN_TOKENS
    # the EA reads: id=p[1] sym=p[2] side=p[3] vol=p[4] sl=p[5] tp=p[6] expiry=p[7] deadline=p[8]
    assert parts[1:7] == ["abc123", "XAUUSDm", "buy", "0.09", "2620.000", "2630.678"]
    for i, name in enumerate(["id", "sym", "side"], start=1):
        assert f"p[{i}]" in src
    assert "(datetime)StringToInteger(p[8])" in src
    assert all(" " not in str(x) for x in parts)


def test_volume_formatting_never_rounds_up():
    from bot.live.trader import volume_str
    assert volume_str(0.0999999, 0.01) == "0.09"
    assert volume_str(0.129, 0.001) == "0.129"
    assert volume_str(1.0, 0.01) == "1.00"
    assert volume_str(3.0, 1.0) == "3"


def test_close_all_retries_until_flat(tmp_path, monkeypatch):
    lt, br, ex = make(tmp_path, T("2025-01-15 15:00:05"))
    br.pos = [{"symbol": "XAUUSDm", "magic": MAGIC, "volume": 0.09, "price_open": 2620.0}]
    sends = {"n": 0}
    real_send = ex.send

    def send(*parts):
        sends["n"] += 1
        if parts[0] == "closeall" and sends["n"] >= 2:
            br.pos = []                                  # flat after the 2nd attempt
        return real_send(*parts)
    ex.send = send
    import bot.live.trader as tr
    monkeypatch.setattr(tr.time, "sleep", lambda s: None)      # restored after this test
    assert lt.close_all("test")
    assert sum(1 for s in ex.sent if s[0] == "closeall") == 2


def test_restart_with_tripped_kill_switch_flattens_first(tmp_path, monkeypatch):
    from bot.live.trader import stop_if_killed
    import bot.live.trader as tr
    monkeypatch.setattr(tr.time, "sleep", lambda s: None)
    RiskState(peak_equity=10_000, killed=True, killed_reason="test").save(tmp_path / "risk_live.json")
    lt, br, ex = make(tmp_path, T("2025-01-16 15:00:05"))
    br.pos = [{"symbol": "XAUUSDm", "magic": MAGIC, "volume": 0.09, "price_open": 2620.0}]
    real_send = ex.send

    def send(*parts):
        if parts[0] == "closeall":
            br.pos = []
        return real_send(*parts)
    ex.send = send
    assert stop_if_killed(lt, dry_run=False) == 3
    assert [s for s in ex.sent if s[0] == "closeall"] and br.pos == []


def test_pending_bot_order_blocks_a_new_entry(tmp_path):
    lt, br, ex = make(tmp_path, T("2025-01-15 15:00:05"))
    br.pending = [{"symbol": "XAUUSDm", "magic": MAGIC, "volume": 0.09, "price_open": 2625.3}]
    lt.step()
    assert not [s for s in ex.sent if s[0] == "open"]
    assert "max_open_per_symbol" in (tmp_path / "live_log.jsonl").read_text()


def test_rebase_equity_after_a_demo_balance_change(tmp_path):
    from bot.live.trader import rebase_equity
    RiskState(peak_equity=1_000, day="2025-01-15", day_start_equity=1_000).save(tmp_path / "risk_live.json")
    br = StubBridge(equity=99_000.0)
    assert rebase_equity(br, tmp_path, clock=lambda: T("2025-01-15 15:00")) == 0
    st = RiskState.load(tmp_path / "risk_live.json")
    assert st.peak_equity == 99_000 and st.day_start_equity == 99_000 and st.day == "2025-01-15"
    br.pos = [{"symbol": "XAUUSDm", "magic": MAGIC, "volume": 0.1, "price_open": 2620.0}]
    assert rebase_equity(br, tmp_path, clock=lambda: T("2025-01-15 15:00")) == 2     # refused while open
    assert rebase_equity(StubBridge(mode="ACCOUNT_TRADE_MODE_REAL"), tmp_path) == 2   # demo only



def test_rebase_after_a_withdrawal_clears_the_day_block_but_not_the_kill_switch(tmp_path):
    # live lesson: a large demo balance correction tripped both the kill switch and
    # the daily limit with no trades. Rebase must re-baseline the day; the kill switch stays explicit.
    from bot.live.trader import rebase_equity
    RiskState(peak_equity=99_000.50, day="2025-01-15", day_start_equity=99_000, day_blocked=True,
              killed=True, killed_reason="drawdown").save(tmp_path / "risk_live.json")
    assert rebase_equity(StubBridge(equity=50_000.50), tmp_path, clock=lambda: T("2025-01-15 08:00")) == 0
    st = RiskState.load(tmp_path / "risk_live.json")
    assert st.peak_equity == st.day_start_equity == 50_000.50
    assert st.day_blocked is False
    assert st.killed is True                      # still needs --reset-kill-switch
    rec = json.loads((tmp_path / "live_log.jsonl").read_text().splitlines()[-1])
    assert rec["before_day_blocked"] is True and rec["before_peak"] == 99_000.50

# ---------------------------------------------------------------- 2026-11-24 live lesson: 'session closed'

def test_trade_session_check_uses_broker_hours_not_quotes():
    from bot.live.trader import in_trade_session
    gold = {"mon": [["00:00", "21:58"], ["23:00", "24:00"]], "tue": [["00:00", "21:58"], ["23:00", "24:00"]],
            "fri": [["00:00", "21:58"]], "sat": [], "sun": [["23:01", "24:00"]]}
    tue = lambda hm: pd.Timestamp(f"2026-11-24 {hm}")          # a Tuesday, server time = UTC
    assert in_trade_session(gold, tue("15:00"))
    assert not in_trade_session(gold, tue("22:40"))          # daily break: the real rejection we hit
    assert not in_trade_session(gold, tue("23:05"))          # reopen: spreads still wide (10-min buffer)
    assert in_trade_session(gold, tue("23:15"))
    assert not in_trade_session(gold, tue("21:55"))          # 5 min before the break
    assert not in_trade_session(gold, pd.Timestamp("2026-11-28 12:00"))   # Saturday
    assert in_trade_session(None, tue("22:40"))              # unknown schedule: broker decides


def test_trader_rejects_signals_outside_broker_session(tmp_path):
    lt, br, ex = make(tmp_path, T("2025-01-15 15:00:05"))
    lt.sessions["XAUUSDm"] = {"wed": [["16:00", "21:58"]]}      # 15:00 is outside
    lt.step()
    assert not [s for s in ex.sent if s[0] == "open"]
    assert "market_closed" in (tmp_path / "live_log.jsonl").read_text()


# ---------------------------------------------------------------- 2026-11-29 EA fix (Codex NO-GO, review3.md)
# An open without a proven outcome is UNKNOWN: it counts, it is on disk before it is sent, and it blocks.

NOW = T("2025-01-15 15:00:05")


class UnsureExec(StubExec):
    """Every open fails with `answer`; settle answers with `state`."""

    def __init__(self, answer=None, state=None):
        super().__init__()
        self.answer = answer or {"ok": False, "error": "no answer to 'open' within 10s"}
        self.state = state or {"ok": False, "error": "no answer to 'settle' within 10s"}

    def send(self, *parts):
        if parts[0] == "settle":
            self.sent.append(parts)
            return dict(self.state)
        if parts[0] == "open":
            self.sent.append(parts)
            return dict(self.answer)
        return super().send(*parts)

    def opens(self):
        return [s for s in self.sent if s[0] == "open"]


def known(position=0, pending=0, deals=0, sent=True, **kw):
    return {"ok": True, "was_used": True, "position": position, "pending": pending, "deals": deals, "sent": sent, **kw}


def unsure(tmp_path, monkeypatch=None, clock=NOW, **kw):
    t = {"now": clock}
    br, ex = StubBridge(bars=mt5_bars()), UnsureExec(**kw)
    lt = LiveTrader(OneSignal(), ["XAUUSDm"], load_settings(), br, ex, state_dir=tmp_path, clock=lambda: t["now"])
    return lt, br, ex, t


def again(lt):
    """Let the same bar produce a new signal (a different one, as far as the trader knows)."""
    lt.last_bar_close.clear()
    lt.seen.clear()


ANSWERS = ["no answer to 'open' within 10s", "duplicate id: already processed", "max open positions reached",
           "cannot persist signal id (exec/done.txt): refused", "order rejected: Request timed out", "expired signal"]


@pytest.mark.parametrize("error", ANSWERS)
def test_any_failed_open_counts_and_blocks_until_proven(tmp_path, error):
    lt, br, ex, t = unsure(tmp_path, answer={"ok": False, "error": error})
    lt.step()
    assert len(ex.opens()) == 1 and lt.risk.state.trades_today == 1
    assert RiskState.load(tmp_path / "risk_live.json").trades_today == 1
    for _ in range(3):
        again(lt)
        lt.step()
    assert len(ex.opens()) == 1 and "unresolved_open" in (tmp_path / "live_log.jsonl").read_text()


def test_the_record_is_on_disk_before_the_order_leaves(tmp_path):
    lt, br, ex, t = unsure(tmp_path)
    seen = {}

    def send(*parts):
        if parts[0] == "open":
            seen["record"] = json.loads((tmp_path / "unresolved_open.json").read_text())
            seen["count"] = RiskState.load(tmp_path / "risk_live.json").trades_today
        raise KeyboardInterrupt                                           # the process dies while sending
    ex.send = send
    with pytest.raises(KeyboardInterrupt):
        lt.step()
    assert seen["record"]["sid"] and seen["count"] == 1
    lt.close()
    lt2, br2, ex2, _ = unsure(tmp_path)
    again(lt2)
    lt2.step()
    assert not ex2.opens() and lt2.risk.state.trades_today == 1           # blocked and counted after a restart


def test_count_survives_a_crash_between_the_two_writes(tmp_path):
    lt, br, ex, t = unsure(tmp_path)
    lt.check_equity()
    lt.ledger.begin("abc", "XAUUSDm", NOW.timestamp() + 30, NOW.timestamp(), day=lt.risk.state.day, trades_today=2)
    lt.close()                                                            # died before risk_live.json was saved
    lt2, *_ = unsure(tmp_path)
    lt2.check_equity()
    assert lt2.risk.state.trades_today == 2


def test_nothing_is_sent_if_the_record_cannot_be_saved(tmp_path, monkeypatch):
    lt, br, ex, t = unsure(tmp_path)
    import bot.live.open_ledger as led

    real = led.os.replace

    def held(src, dst, *a, **k):
        if str(dst).endswith("unresolved_open.json"):
            raise PermissionError("held by a virus scan")
        return real(src, dst, *a, **k)
    monkeypatch.setattr(led.os, "replace", held)
    lt.step()
    assert not ex.opens() and "cannot_persist" in (tmp_path / "live_log.jsonl").read_text()


def test_nothing_is_sent_if_the_risk_state_cannot_be_saved(tmp_path, monkeypatch):
    lt, br, ex, t = unsure(tmp_path)
    real = lt.save

    def save():
        if lt.ledger.record is not None:
            raise PermissionError("held")
        real()
    monkeypatch.setattr(lt, "save", save)
    lt.step()
    assert not ex.opens() and lt.ledger.record is not None                # stays blocked until settled


@pytest.mark.parametrize("bad", ["", "{", "[]", "{}", '{"sid": "a"}', '{"sid": 1, "expiry": 1, "sent_at": 1}',
                                 '{"sid": "a", "expiry": null, "sent_at": 1}'])
def test_an_unreadable_record_refuses_to_start(tmp_path, bad):
    (tmp_path / "unresolved_open.json").write_text(bad)
    with pytest.raises(SystemExit, match="an order may be open"):
        unsure(tmp_path)


@pytest.mark.parametrize("state", [{"ok": False, "error": "x"}, {"ok": False}, known(pending=1), known(),
                                   known(sent=False), {"ok": True}, known(position="?"), known(sent=None)])
def test_unproven_answers_keep_it_blocked(tmp_path, state):
    lt, br, ex, t = unsure(tmp_path, state=state)
    lt.step()
    again(lt)
    lt.step()
    assert len(ex.opens()) == 1 and lt.ledger.record is not None


@pytest.mark.parametrize("state,outcome", [(known(position=7), "open"), (known(deals=1), "closed"),
                                           (known(deals=2), "closed")])
def test_proven_outcomes_unblock(tmp_path, state, outcome):
    lt, br, ex, t = unsure(tmp_path, state=state)
    lt.step()
    assert lt.settle_unresolved() and lt.ledger.record is None and not (tmp_path / "unresolved_open.json").exists()
    assert f'"outcome": "{outcome}"' in (tmp_path / "live_log.jsonl").read_text()


def test_never_sent_is_believed_only_after_expiry(tmp_path):
    lt, br, ex, t = unsure(tmp_path, state=known(sent=False))
    lt.step()
    t["now"] = NOW + pd.Timedelta(seconds=30)
    assert not lt.settle_unresolved()
    t["now"] = NOW + pd.Timedelta(seconds=31)
    assert lt.settle_unresolved()


def test_handed_to_the_broker_but_invisible_needs_the_horizon_and_two_lookups(tmp_path):
    lt, br, ex, t = unsure(tmp_path, state=known())
    lt.step()
    for s, ok in [(31, False), (599, False)]:
        t["now"] = NOW + pd.Timedelta(seconds=s)
        assert lt.settle_unresolved() is ok
    lt.close()                                                            # a restart starts the lookups again
    lt, br, ex, t = unsure(tmp_path, state=known())
    for s, ok in [(700, False), (759, False), (760, True)]:
        t["now"] = NOW + pd.Timedelta(seconds=s)
        assert lt.settle_unresolved() is ok, s


def test_a_pending_order_restarts_the_lookups(tmp_path):
    lt, br, ex, t = unsure(tmp_path, state=known())
    lt.step()
    t["now"] = NOW + pd.Timedelta(seconds=650)
    assert not lt.settle_unresolved()
    ex.state = known(pending=1)
    t["now"] = NOW + pd.Timedelta(seconds=720)
    assert not lt.settle_unresolved()
    ex.state = known()
    t["now"] = NOW + pd.Timedelta(seconds=730)
    assert not lt.settle_unresolved()


def test_an_order_that_turns_out_filled_after_a_limit_is_closed(tmp_path, monkeypatch):
    import bot.live.trader as tr
    monkeypatch.setattr(tr.time, "sleep", lambda s: None)
    lt, br, ex, t = unsure(tmp_path)
    lt.step()
    lt.risk.state.day_blocked = True
    ex.state = known(position=7)
    br.pos = [{"symbol": "XAUUSDm", "magic": MAGIC, "volume": 0.09, "price_open": 2620.0}]
    assert not lt.settle_unresolved() and lt.ledger.record is not None    # close-all failed: keep trying
    assert [s for s in ex.sent if s[0] == "closeall"]
    br.pos = []
    assert lt.settle_unresolved()


def test_accepted_but_not_found_stays_unresolved(tmp_path, monkeypatch):
    import bot.live.trader as tr
    monkeypatch.setattr(tr.time, "sleep", lambda s: None)
    lt, br, ex, t = unsure(tmp_path, answer={"ok": True, "fill_price": 2625.3})
    lt.step()
    assert lt.ledger.record is not None
    again(lt)
    lt.step()
    assert len(ex.opens()) == 1


@pytest.mark.parametrize("where,cleared", [("pos", True), ("pending", False)])
def test_accepted_and_visible(tmp_path, monkeypatch, where, cleared):
    import bot.live.trader as tr
    monkeypatch.setattr(tr.time, "sleep", lambda s: None)
    lt, br, ex, t = unsure(tmp_path, answer={"ok": True, "fill_price": 2625.3})
    real = ex.send

    def send(*parts):
        if parts[0] == "open":
            setattr(br, where, [{"symbol": "XAUUSDm", "magic": MAGIC, "volume": 0.09, "price_open": 2625.3,
                                 "comment": f"b:{parts[1]}:1", "ticket": 5}])
        return real(*parts)
    ex.send = send
    lt.step()
    assert (lt.ledger.record is None) is cleared                          # "placed" is not filled yet


def test_bridge_silence_after_the_order_is_not_a_crash_and_not_resolved(tmp_path, monkeypatch):
    import bot.live.trader as tr
    from bot.mt5_bridge import BridgeError
    monkeypatch.setattr(tr.time, "sleep", lambda s: None)
    lt, br, ex, t = unsure(tmp_path, answer={"ok": True, "fill_price": 2625.3})
    real, real_pos = ex.send, br.positions

    def silent():
        raise BridgeError("no answer to 'positions'")

    def send(*parts):
        if parts[0] == "open":
            br.positions = silent
        return real(*parts)
    ex.send = send
    lt.step()
    assert lt.ledger.record is not None and '"event": "open"' in (tmp_path / "live_log.jsonl").read_text()


def test_not_sent_is_the_only_failure_that_unblocks_at_once(tmp_path):
    lt, br, ex, t = unsure(tmp_path, answer={"ok": False, "not_sent": True, "error": "not sent: ExecutorEA is not running"})
    lt.step()
    assert lt.ledger.record is None and lt.risk.state.trades_today == 1   # still counted: conservative


def test_a_record_that_cannot_be_deleted_keeps_blocking(tmp_path, monkeypatch):
    lt, br, ex, t = unsure(tmp_path, state=known(position=7))
    lt.step()
    from pathlib import Path
    real = Path.unlink

    def unlink(self, missing_ok=False):
        if self.name == "unresolved_open.json":
            raise PermissionError("held")
        return real(self, missing_ok=missing_ok)
    monkeypatch.setattr(Path, "unlink", unlink)
    assert not lt.settle_unresolved() and lt.ledger.record is not None


def test_dry_run_neither_sends_settle_nor_touches_the_record(tmp_path):
    lt, br, ex, t = unsure(tmp_path, state=known(position=7))
    lt.step()
    lt.close()
    lt, br, ex, t = unsure(tmp_path, state=known(position=7))
    lt.dry_run = True
    lt.step()
    assert ex.sent == [] and (tmp_path / "unresolved_open.json").exists()


def test_startup_with_kill_switch_is_not_flat_while_an_order_is_unknown(tmp_path, monkeypatch):
    from bot.live.trader import stop_if_killed
    import bot.live.trader as tr
    monkeypatch.setattr(tr.time, "sleep", lambda s: None)
    lt, br, ex, t = unsure(tmp_path)
    lt.step()
    lt.risk.state.killed = True
    assert stop_if_killed(lt, dry_run=False) == 3
    assert json.loads((tmp_path / "live_log.jsonl").read_text().splitlines()[-1])["flat"] is False


def test_rebase_is_refused_while_an_order_is_unknown(tmp_path):
    from bot.live.trader import rebase_equity
    lt, br, ex, t = unsure(tmp_path)
    lt.step()
    assert rebase_equity(StubBridge(), tmp_path, clock=lambda: NOW) == 2


def test_contract_protocol_number_matches_the_ea():
    import re
    from bot.live import trader
    src = (trader.ROOT / "mql5" / "ExecutorEA.mq5").read_text(encoding="utf-8")
    assert int(re.search(r"#define EXEC_PROTOCOL (\d+)", src).group(1)) == trader.EXEC_PROTOCOL
    assert 'KI("protocol", EXEC_PROTOCOL)' in src and "InpPollMs         = 200;" in src


def exec_client(tmp_path, answer, age=0.0, **hb):
    """The real ExecClient in front of an EA that answers every request with `answer`."""
    import os
    from bot.live.trader import ExecClient

    class C(ExecClient):
        requests = []

        def request(self, *parts):
            self.requests = self.requests + [parts]
            if isinstance(answer, Exception):
                raise answer
            return answer
    c = C(tmp_path, 1.0)
    c.heartbeat.parent.mkdir(parents=True, exist_ok=True)
    c.heartbeat.write_text(json.dumps({"demo": True, "algo_trading": True, "protocol": 2, **hb}))
    t = c.heartbeat.stat().st_mtime - age
    os.utime(c.heartbeat, (t, t))
    return c


OPEN = ("open", "abc", "XAUUSDm", "buy", "0.01", "1", "0", "1", "2")


@pytest.mark.parametrize("kw", [{"protocol": 1}, {"protocol": None}, {"demo": False}, {"algo_trading": False}, {"age": 6.0}])
def test_client_never_sends_an_open_to_an_unsafe_executor(tmp_path, kw):
    c = exec_client(tmp_path, {"id": "abc", "ok": True}, **kw)
    r = c.send(*OPEN)
    assert r["ok"] is False and r["not_sent"] is True and c.requests == []
    assert c.send("close", "abc", "5")["ok"] is True                      # a close is never held back


@pytest.mark.parametrize("answer", [{"id": "other", "ok": True}, {"ok": True}, {"id": "abc"}, {"id": "abc", "ok": "true"},
                                    {"id": "abc", "ok": 1}, [], "x", None,
                                    {"id": "abc", "ok": False, "not_sent": True}, OSError("disk"), PermissionError("held")])
def test_client_accepts_only_a_clear_yes_for_this_id(tmp_path, answer):
    r = exec_client(tmp_path, answer).send(*OPEN)
    assert r["ok"] is False and not r.get("not_sent")


@pytest.mark.parametrize("text", ["", "[]", "{", "7"])
def test_client_unreadable_heartbeat_means_not_ready(tmp_path, text):
    c = exec_client(tmp_path, {"id": "abc", "ok": True})
    c.heartbeat.write_text(text)
    assert c.send(*OPEN)["not_sent"] is True


def test_main_refuses_an_old_executor_before_anything_else(tmp_path, monkeypatch, capsys):
    import bot.live.trader as tr
    c = exec_client(tmp_path, {}, protocol=1)
    monkeypatch.setattr(tr, "ExecClient", lambda timeout: c)
    monkeypatch.setattr(tr, "MT5Bridge", lambda timeout: None)
    monkeypatch.setattr(tr, "LiveTrader", lambda *a, **k: pytest.fail("must not start"))
    assert tr.main([]) == 2 and "recompile" in capsys.readouterr().err


def test_main_refuses_while_another_program_holds_the_order_lock(tmp_path, monkeypatch, capsys):
    import bot.live.trader as tr
    holder, c = exec_client(tmp_path, {}), exec_client(tmp_path, {})
    assert holder.acquire_orders()
    monkeypatch.setattr(tr, "ExecClient", lambda timeout: c)
    monkeypatch.setattr(tr, "MT5Bridge", lambda timeout: None)
    monkeypatch.setattr(tr, "LiveTrader", lambda *a, **k: pytest.fail("must not start"))
    assert tr.main([]) == 2 and "another program" in capsys.readouterr().err
    holder.release_orders()


def test_the_ledger_never_forgets_an_unresolved_order(tmp_path):
    from bot.live.open_ledger import OpenLedger
    led = OpenLedger(tmp_path)
    led.begin("a", "XAUUSDm", 1.0, 0.0)
    with pytest.raises(RuntimeError, match="unresolved"):
        led.begin("b", "XAUUSDm", 1.0, 0.0)
    assert OpenLedger(tmp_path).record["sid"] == "a"
