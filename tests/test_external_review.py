"""Findings of an external review of the public copy (pasted by the owner, 2026-11-30), reproduced first."""

import json

import pytest
from test_scalper import Clk, events, make, rising, run_for, run_until_open

from bot.mt5_bridge import BridgeError
from bot.risk.engine import RiskState


def mt5(br, ex, delay=0.0, close="removes", placed=False):
    """Make the stubs behave like MT5: an open creates a position, a close removes it."""
    def on_open(parts):
        pos = {"ticket": 888, "symbol": "XAUUSDm", "volume": float(parts[4]), "magic": 20261124, "price_open": 2626.1,
               "comment": f"b:{parts[1]}:{parts[8]}"}
        br.when, br.new = br.clk.t + delay, pos
    real = br.positions

    def positions():
        if getattr(br, "new", None) and br.clk.t >= br.when:
            br.pos.append(br.new)
            br.new = None
        return real()
    br.positions, ex.on_open = positions, on_open
    if placed:
        ex.open_result = {"ok": True, "placed_only": True, "fill_price": 0.0, "order": 777, "volume": 0.01, "send_ms": 90.0}
    ex.br = None                                                         # removal is handled here
    send = ex.send

    def send2(*p):
        r = send(*p)
        if p[0] == "close" and r.get("ok") and close == "removes":
            br.pos[:] = []
        return r
    ex.send = send2


def opened(tmp_path, dt=0.25, **kw):
    sc, br, ex, clk = make(tmp_path)
    mt5(br, ex, **kw)
    br.mid = rising
    run_until_open(sc, clk, ex, dt=dt)
    return sc, br, ex, clk


# ------------------------------------------------------------------ 2. PLACED is not filled
def test_a_placed_order_is_not_an_open_trade(tmp_path):
    sc, br, ex, clk = opened(tmp_path, placed=True, delay=1e9)           # accepted, never filled
    assert sc.trade is None and sc.halted
    run_for(sc, clk, 3)
    assert not ex.of("close") and not events(tmp_path, "closed_by_mt5")
    assert len(ex.of("open")) == 1 and sc.stats["trades"] == 0


def test_a_placed_order_that_fills_later_is_closed_as_stray_before_anything_new_opens(tmp_path):
    sc, br, ex, clk = opened(tmp_path, placed=True, delay=1.5)
    run_for(sc, clk, 5)
    assert [c[2] for c in ex.of("close")] == [888] and len(ex.of("open")) == 1


@pytest.mark.parametrize("bad", [{"fill_price": 0.0}, {"fill_price": None}, {"fill_price": "nan"}, {"fill_price": "x"}])
def test_an_answer_without_a_real_fill_price_is_not_an_open_trade(tmp_path, bad):
    sc, br, ex, clk = make(tmp_path)
    mt5(br, ex, delay=1e9)
    ex.open_result = {"ok": True, "order": 777, "volume": 0.01, "send_ms": 90.0, **bad}
    br.mid = rising
    run_until_open(sc, clk, ex)
    assert sc.trade is None and sc.halted


def test_never_seen_and_no_such_position_is_unverified_not_closed(tmp_path):
    """Order ticket used as position ticket, position never visible: nothing proves that it is gone."""
    sc, br, ex, clk = opened(tmp_path, delay=1e9)
    ex.close_result = {"ok": False, "error": "no such position"}
    run_for(sc, clk, 2)
    assert not events(tmp_path, "closed_by_mt5") and sc.trade is None and sc.halted
    assert events(tmp_path, "unverified") and sc.stats["unknown_exit"] == 1
    n = len(ex.of("open"))
    run_for(sc, clk, 2)
    assert len(ex.of("open")) == n                                       # blocked until MT5 is flat after the deadline


def test_seen_and_then_gone_is_closed_by_mt5(tmp_path):
    sc, br, ex, clk = opened(tmp_path)
    run_for(sc, clk, 0.5)
    br.pos[:] = []                                                       # stop-loss hit
    ex.close_result = {"ok": False, "error": "no such position"}
    run_for(sc, clk, 2)
    assert events(tmp_path, "closed_by_mt5") and not sc.halted


# ------------------------------------------------------------------ 2. a close is verified in MT5
def test_close_reported_ok_but_position_still_open_is_retried(tmp_path):
    sc, br, ex, clk = opened(tmp_path, close="stays")
    run_for(sc, clk, 2.5)
    assert len(ex.of("close")) >= 2 and not events(tmp_path, "close") and sc.stats["trades"] == 0
    br.pos[:] = []
    run_for(sc, clk, 2)
    assert len(events(tmp_path, "close")) == 1 and sc.trade is None


def test_close_is_not_recorded_when_the_lookup_fails(tmp_path):
    sc, br, ex, clk = opened(tmp_path)
    run_for(sc, clk, 0.5)
    real = br.positions

    def broken():
        raise BridgeError("no answer to 'positions'")
    br.positions = broken
    run_for(sc, clk, 1.0)
    assert not events(tmp_path, "close") and sc.stats["trades"] == 0
    br.positions = real
    ex.close_result = {"ok": False, "error": "no such position"}          # it did close the first time
    run_for(sc, clk, 2)
    c = events(tmp_path, "close")
    assert len(c) == 1 and c[0]["exit"] == 2626.0                        # the price of the answer that closed it


@pytest.mark.parametrize("result", ["closed at 0.000", "closed at nan", "order placed"])
def test_a_close_without_a_price_is_an_unknown_exit_not_a_huge_loss(tmp_path, result):
    sc, br, ex, clk = opened(tmp_path)
    ex.close_result = {"ok": True, "result": result}
    run_for(sc, clk, 2)
    assert sc.stats["trades"] >= 1 and sc.stats["unknown_exit"] >= 1 and sc.stats["pnl_usd"] == 0


def test_exit_after_a_failed_close_still_ends(tmp_path):
    sc, br, ex, clk = opened(tmp_path, close="stays")
    assert sc.run(minutes=0.02, sleep=lambda s: setattr(clk, "t", clk.t + max(s, 0.05))) == 0
    assert "may still be open" in (tmp_path / "scalper_log.jsonl").read_text() or events(tmp_path, "halted")


# ------------------------------------------------------------------ 3A. the hold starts at the fill
def test_the_hold_is_measured_from_the_fill_not_from_the_answer(tmp_path):
    sc, br, ex, clk = make(tmp_path)
    mt5(br, ex)
    send = ex.send

    def slow(*p):
        if p[0] == "open":
            clk.t += 0.6                                                 # OrderSend took 600 ms
            return {**send(*p), "send_ms": 600.0}
        return send(*p)
    ex.send = slow
    br.mid = rising
    run_until_open(sc, clk, ex)
    assert sc.trade.opened == pytest.approx(clk.t - 0.3)                 # the fill is about half a round trip old
    assert sc.trade.close_at == pytest.approx(clk.t - 0.3 + 1.0)


@pytest.mark.parametrize("ms", [None, "x", -50, float("nan"), 1e9])
def test_a_senseless_send_time_never_moves_the_fill_before_the_request(tmp_path, ms):
    sc, br, ex, clk = make(tmp_path)
    mt5(br, ex)
    ex.open_result = {"ok": True, "fill_price": 2626.1, "order": 777, "volume": 0.01, "send_ms": ms}
    br.mid = rising
    t = []
    send = ex.send

    def spy(*p):
        if p[0] == "open":
            t.append(clk.t)
            clk.t += 0.2
        return send(*p)
    ex.send = spy
    run_until_open(sc, clk, ex)
    assert t[0] <= sc.trade.opened <= clk.t


# ------------------------------------------------------------------ 3B. fresh price
def test_a_price_older_than_one_second_gives_no_entry(tmp_path):
    sc, br, ex, clk = make(tmp_path)
    assert sc.cfg["max_quote_age_s"] <= 1.0
    br.mid = rising
    run_for(sc, clk, 9)
    br.frozen = True                                                     # no new tick from here on
    br.mid = lambda t: 2650.0
    run_for(sc, clk, 1.0)
    n = len(ex.of("open"))
    run_for(sc, clk, 20)
    assert len(ex.of("open")) == n


def test_the_signal_is_checked_again_on_a_fresh_price_right_before_sending(tmp_path):
    sc, br, ex, clk = make(tmp_path)
    br.mid = rising
    run_for(sc, clk, 8.0)
    sc.check = lambda: None                                              # only decide() asks for the account now
    real = br.account

    def account():                                                       # that request took a while; the move is gone
        clk.t += 0.3
        br.mid = lambda t: 2600.0
        return real()
    br.account = account
    for _ in range(40):
        clk.t += 0.25
        sc.step()
        if events(tmp_path, "signal_rejected") or ex.of("open"):
            break
    assert not ex.of("open") and events(tmp_path, "signal_rejected")[0]["reason"] == "signal_gone"


def test_the_order_uses_the_fresh_price(tmp_path):
    sc, br, ex, clk = make(tmp_path)
    br.mid = rising
    real = br.account

    def account():
        clk.t += 0.5
        return real()
    br.account = account
    run_until_open(sc, clk, ex, dt=0.25)
    e = events(tmp_path, "open")[-1]
    assert e["entry_quote"] == pytest.approx(rising(clk.t) + 0.08, abs=0.11)


# ------------------------------------------------------------------ 1. only a strategy that passed the gate may trade
def criteria(**over):
    from bot.validation.approval import REQUIRED
    return {k: True for k in REQUIRED} | over


def write_record(d, strategy, settings, passed=True, crit=None, **over):
    from bot.validation import approval
    rec = {"config": json.loads(json.dumps(strategy.describe())), "passed": passed, "criteria": crit or criteria(),
           "fingerprint": approval.fingerprint(), "settings": approval.settings_key(settings), **over}
    (d / "gate_x.json").write_text(json.dumps(rec))


@pytest.fixture
def orb():
    from bot.live.trader import make_strategy
    return make_strategy()


def ok(orb, d, settings=None):
    from bot.config import load_settings
    from bot.validation.approval import approved
    return approved(orb.describe(), settings or load_settings(), d)


def test_nothing_in_this_project_is_approved_today(orb):
    from bot.config import load_settings
    from bot.validation.approval import REPORTS, approved
    good, why = approved(orb.describe(), load_settings(), REPORTS)
    assert good is False and "gate" in why


def test_exact_configuration_with_a_full_pass_is_approved(orb, tmp_path):
    from bot.config import load_settings
    write_record(tmp_path, orb, load_settings())
    assert ok(orb, tmp_path) == (True, "")


@pytest.mark.parametrize("change", ["param", "name", "passed", "criterion", "missing", "extra_false", "fingerprint", "cost", "risk",
                                    "garbage", "list", "truthy"])
def test_anything_else_is_refused(orb, tmp_path, change):
    import copy
    from bot.config import load_settings
    from bot.strategies.orb import OpeningRangeBreakout
    s = load_settings()
    if change == "param":
        write_record(tmp_path, OpeningRangeBreakout(symbols=["XAUUSDm"], session="new_york", range_minutes=30, tp_r=1.0), s)
    elif change == "name":
        write_record(tmp_path, orb, s, config={**orb.describe(), "name": "other"})
    elif change == "passed":
        write_record(tmp_path, orb, s, passed=False)
    elif change == "criterion":
        write_record(tmp_path, orb, s, crit=criteria(oos_profit_factor=False))
    elif change == "missing":
        c = criteria()
        del c["deflated_sharpe"]
        write_record(tmp_path, orb, s, crit=c)
    elif change == "extra_false":
        write_record(tmp_path, orb, s, crit=criteria(new_check=False))
    elif change == "fingerprint":
        write_record(tmp_path, orb, s, fingerprint="0" * 64)
    elif change in ("cost", "risk"):
        write_record(tmp_path, orb, s)
        s = copy.deepcopy(s)
        s["execution" if change == "cost" else "risk"]["latency_ms" if change == "cost" else "risk_per_trade_pct"] = 1
    elif change == "garbage":
        (tmp_path / "gate_x.json").write_text("{")
    elif change == "list":
        (tmp_path / "gate_x.json").write_text("[]")
    elif change == "truthy":
        write_record(tmp_path, orb, s, passed="true")
    good, why = ok(orb, tmp_path, s)
    assert good is False and why


def test_a_failed_result_for_this_configuration_is_named(orb, tmp_path):
    from bot.config import load_settings
    write_record(tmp_path, orb, load_settings(), passed=False, crit=criteria(oos_profit_factor=False))
    assert "oos_profit_factor" in ok(orb, tmp_path)[1]


def test_walk_forward_records_a_pass_only_for_one_configuration_used_in_every_fold(tmp_path):
    import pandas as pd
    from bot.config import load_settings
    from bot.strategies.daily_trend import DailyTrend
    from bot.validation.approval import approved, write_gate_record
    from bot.validation.gate import Criterion, GateReport
    from bot.validation.approval import REQUIRED

    class Cls(DailyTrend):
        def __init__(self, **p):
            super().__init__(symbols=["XAUUSDm"], **p)
    rep = GateReport({k: Criterion(True, 1, "x") for k in REQUIRED}, True, "PASS")
    a, b = {"lookback": 20, "stop_atr": 1.5}, {"lookback": 60, "stop_atr": 1.5}
    s = load_settings()
    write_gate_record(tmp_path / "gate_mixed.json", Cls, pd.DataFrame({"chosen_params": [a, b]}), rep, s)
    assert not approved(Cls(**a).describe(), s, tmp_path)[0] and not approved(Cls(**b).describe(), s, tmp_path)[0]
    write_gate_record(tmp_path / "gate_none.json", Cls, pd.DataFrame({"chosen_params": [a, None]}), rep, s)
    assert not approved(Cls(**a).describe(), s, tmp_path)[0]
    write_gate_record(tmp_path / "gate_same.json", Cls, pd.DataFrame({"chosen_params": [a, a]}), rep, s)
    assert approved(Cls(**a).describe(), s, tmp_path) == (True, "") and not approved(Cls(**b).describe(), s, tmp_path)[0]


class Started(Exception):
    pass


def trader_main(tmp_path, monkeypatch, argv=(), killed=False, good=False):
    import bot.live.trader as tr
    from test_live_trader import StubBridge, exec_client, mt5_bars
    c = exec_client(tmp_path, {"id": "x", "ok": True})
    monkeypatch.setattr(tr, "ExecClient", lambda timeout: c)
    monkeypatch.setattr(tr, "MT5Bridge", lambda timeout: StubBridge(bars=mt5_bars()))
    monkeypatch.setattr(tr, "STATE_DIR", tmp_path / "state")
    real = tr.LiveTrader

    class T(real):
        def __init__(self, *a, **k):
            super().__init__(*a, **{**k, "state_dir": tmp_path / "state"})

        def run(self):
            raise Started

        def step(self):
            raise Started
    monkeypatch.setattr(tr, "LiveTrader", T)
    monkeypatch.setattr(tr, "approved", lambda *a: (good, "" if good else "it has not passed the validation gate"))
    if killed:
        (tmp_path / "state").mkdir(exist_ok=True)
        RiskState(peak_equity=10_000, killed=True).save(tmp_path / "state" / "risk_live.json")
    try:
        return tr.main(list(argv)), c
    finally:
        c.release_orders()


@pytest.mark.parametrize("argv", [(), ("--once",)])
def test_live_trader_refuses_a_strategy_without_a_pass(tmp_path, monkeypatch, capsys, argv):
    code, c = trader_main(tmp_path, monkeypatch, argv)
    assert code == 4 and "validation gate" in capsys.readouterr().err and c.requests == []


@pytest.mark.parametrize("argv,good", [(("--dry-run",), False), ((), True)])
def test_dry_run_and_an_approved_strategy_start(tmp_path, monkeypatch, argv, good):
    with pytest.raises(Started):
        trader_main(tmp_path, monkeypatch, argv, good=good)


def test_a_tripped_kill_switch_still_flattens_first(tmp_path, monkeypatch):
    code, c = trader_main(tmp_path, monkeypatch, killed=True)
    assert code == 3 and [r[0] for r in c.requests] == ["closeall"]


def test_live_scalper_refuses_without_a_pass(monkeypatch, tmp_path, capsys):
    import bot.live.scalper as sm
    from test_scalper import live_main
    real = sm.approved
    with pytest.raises(RuntimeError, match="STARTED"):
        live_main(monkeypatch, tmp_path)                                 # gate stubbed open there
    assert real({"name": "scalp_1s"}, {}, tmp_path)[0] is False


def test_live_scalper_main_stops_at_the_gate(monkeypatch, tmp_path, capsys):
    import bot.live.scalper as sm
    import test_scalper as ts

    class S:
        def __init__(self, *a, **k):
            self.cfg, self.symbol = {}, "BTCUSDm"
            self.risk = type("R", (), {"state": type("St", (), {"killed": False})()})()

        def run(self, m):
            raise AssertionError("must not run")

        def close(self):
            pass

        def log(self, *a, **k):
            pass

        def describe(self):
            return {"name": "scalp_1s"}
    ts.ready_heartbeat(tmp_path)
    real = sm.ExecClient
    monkeypatch.setattr(sm, "ExecClient", lambda timeout: real(tmp_path, timeout))
    monkeypatch.setattr(sm, "MT5Bridge", lambda timeout: None)
    monkeypatch.setattr(sm, "STATE_DIR", tmp_path / "state" / "scalper")
    monkeypatch.setattr(sm, "Scalper", S)
    assert sm.main([]) == 4 and "validation gate" in capsys.readouterr().err


# ------------------------------------------------------------------ Codex / Copilot, 2026-11-30: limits survive a crash
def test_a_tripped_limit_is_on_disk_before_positions_are_closed(tmp_path):
    from test_live_trader import T, make as make_trader
    lt, br, ex = make_trader(tmp_path, T("2025-01-15 15:00:05"))
    lt.check_equity()
    seen = {}

    def send(*p):
        seen["killed"] = RiskState.load(tmp_path / "risk_live.json").killed
        raise KeyboardInterrupt
    ex.send = send
    br.equity = 8_900.0
    with pytest.raises(KeyboardInterrupt):
        lt.check_equity()
    assert seen["killed"] is True


def failing_save(monkeypatch):
    monkeypatch.setattr(RiskState, "save", lambda self, p, *a, **k: (_ for _ in ()).throw(PermissionError("held")))


def test_trader_a_limit_that_cannot_be_saved_still_closes_and_blocks_the_next_start(tmp_path, monkeypatch):
    from test_live_trader import T, make as make_trader
    lt, br, ex = make_trader(tmp_path, T("2025-01-15 15:00:05"))
    lt.check_equity()
    failing_save(monkeypatch)
    br.equity = 8_900.0
    with pytest.raises(PermissionError):
        lt.check_equity()
    assert [p[0] for p in ex.sent] == ["closeall"]
    lt.close()
    monkeypatch.undo()                                                   # the disk works again; it still says "not tripped"
    lt2, br2, ex2 = make_trader(tmp_path, T("2025-01-15 15:00:05"))
    assert lt2.risk.state.killed and "BLOCKED" in lt2.risk.state.killed_reason
    lt2.step()
    assert not [p for p in ex2.sent if p[0] == "open"]


def test_scalper_a_limit_that_cannot_be_saved_still_closes_and_blocks_the_next_start(tmp_path, monkeypatch):
    sc, br, ex, clk = make(tmp_path)
    sc.check()
    br.pos = [{"ticket": 5, "symbol": "XAUUSDm", "volume": 0.01, "price_open": 2625, "magic": 20261124,
               "comment": "b:s0123456789abcd:1736953213"}]
    failing_save(monkeypatch)
    br.equity = 440.0
    with pytest.raises(PermissionError):
        sc.check()
    assert [c[2] for c in ex.of("close")] == [5]
    sc.close()
    sc2, *_ = make(tmp_path)
    assert sc2.risk.state.killed and "BLOCKED" in sc2.risk.state.killed_reason and sc2.gate() == "killed"


@pytest.mark.parametrize("which", ["trader", "scalper"])
def test_reset_clears_the_block_note(tmp_path, monkeypatch, which):
    import bot.live.scalper as sm
    import bot.live.trader as tr
    mod = tr if which == "trader" else sm
    monkeypatch.setattr(mod, "STATE_DIR", tmp_path)
    (tmp_path / "BLOCKED.txt").write_text("x")
    assert mod.main(["--reset-kill-switch"]) == 0 and not (tmp_path / "BLOCKED.txt").exists()


def test_a_tripped_limit_does_not_wait_a_second_for_a_busy_file_before_closing(tmp_path, monkeypatch):
    sc, br, ex, clk = make(tmp_path)
    sc.check()
    waits = []
    monkeypatch.setattr(RiskState, "save", lambda self, p, retry_s=1.0: waits.append(retry_s))
    br.equity = 440.0
    sc.check()
    assert min(waits) <= 0.2


# ------------------------------------------------------------------ guards that survived being broken on purpose
def test_placed_with_a_price_is_still_not_filled(tmp_path):
    sc, br, ex, clk = make(tmp_path)
    mt5(br, ex, delay=1e9)
    ex.open_result = {"ok": True, "placed_only": True, "fill_price": 2626.1, "order": 777, "volume": 0.01}
    br.mid = rising
    run_until_open(sc, clk, ex)
    assert sc.trade is None and sc.halted


def test_a_mixed_walk_forward_is_never_recorded_as_passed(tmp_path):
    import pandas as pd
    from bot.config import load_settings
    from bot.strategies.daily_trend import DailyTrend
    from bot.validation.approval import REQUIRED, write_gate_record
    from bot.validation.gate import Criterion, GateReport
    rep = GateReport({k: Criterion(True, 1, "x") for k in REQUIRED}, True, "PASS")
    a, b = {"lookback": 20, "stop_atr": 1.5}, {"lookback": 60, "stop_atr": 1.5}
    write_gate_record(tmp_path / "gate_m.json", DailyTrend, pd.DataFrame({"chosen_params": [a, b]}), rep, load_settings())
    rec = json.loads((tmp_path / "gate_m.json").read_text())
    assert rec["passed"] is False and rec["config"] is None and rec["note"]


def test_a_limit_that_cannot_be_saved_stops_the_program(tmp_path, monkeypatch):
    sc, br, ex, clk = make(tmp_path)
    sc.check()
    failing_save(monkeypatch)
    br.equity = 440.0
    with pytest.raises(PermissionError):
        sc.refresh_account()
