"""Trend paper runner: no order path, one decision a day, honest fills, survives a restart."""

import ast
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
from test_daily_trend import hourly

from bot.config import load_settings
from bot.mt5_bridge import BridgeError
from bot.strategies.daily_trend import DailyTrend

PATH = Path(__file__).resolve().parents[1] / "scripts" / "paper_trend.py"
_spec = importlib.util.spec_from_file_location("paper_trend", PATH)
pt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pt)

ENTRY = pd.Timestamp("2025-02-26 00:00", tz="UTC")               # 19:00 New York on Feb 25 -> trading day Feb 26
DEADLINE = pd.Timestamp("2025-02-26 21:45", tz="UTC")


class Br:
    def __init__(self, drift=3.0, mode="ACCOUNT_TRADE_MODE_DEMO"):
        self.b, self.mode, self.t, self.age = hourly(days=60, drift=drift)["XAUUSDm"], mode, ENTRY, 0
        self.bid = round(float(self.b.loc[self.b["close_time"] == ENTRY, "close"].iloc[0]), 3)
        self.down = False

    def heartbeat_age(self):
        return 1.0

    def account(self):
        return {"trade_mode": self.mode, "currency": "USD", "equity": 50_000.0}

    def spec(self, s):
        return {"contract_size": 100.0, "digits": 3, "point": 0.001, "volume_min": 0.01, "volume_step": 0.01,
                "volume_max": 200.0, "profit_currency": "USD", "margin_currency": "USD"}

    def quote(self, s):
        if self.down:
            raise BridgeError("no answer")
        return {"bid": self.bid, "ask": round(self.bid + 0.2, 3), "time_msc": (self.t.timestamp() - self.age) * 1000}

    def rates(self, s, tf, n):
        assert tf == "H1"
        rows = [[ts.strftime("%Y.%m.%d %H:%M:%S"), r.open, r.high, r.low, r.close, 10, 200]
                for ts, r in self.b[self.b.index <= self.t].iterrows()]   # includes the bar still forming
        return {"bars": rows[-n:], "server_gmt_offset_minutes": 0}


def make(tmp_path, br=None, at=ENTRY + pd.Timedelta(seconds=5)):
    br = br or Br()
    br.t = at
    return pt.PaperTrend(load_settings(), br, tmp_path, clock=lambda: br.t, strategy=DailyTrend(symbols=["XAUUSDm"], lookback=20)), br


def log(tmp_path):
    return [json.loads(x) for x in (tmp_path / "log.jsonl").read_text().splitlines()]


def test_no_order_client_is_imported_or_used():
    tree = ast.parse(PATH.read_text(encoding="utf-8"))
    names = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"ExecClient", "LiveTrader", "Scalper", "send", "open_request"}


@pytest.mark.parametrize("drift,side", [(3.0, 1), (-3.0, -1)])
def test_opens_once_at_the_quote_in_the_trend_direction(tmp_path, drift, side):
    bot, br = make(tmp_path, Br(drift))
    bot.step()
    p = bot.state["position"]
    assert p["side"] == side and p["entry"] == pytest.approx(br.bid + 0.2 if side == 1 else br.bid)
    assert pd.Timestamp(p["exit_at"]) == DEADLINE and (p["entry"] - p["sl"]) * side > 0
    risk = abs(p["entry"] - p["sl"]) * p["volume"] * 100
    assert 0 < risk <= 250.0                                       # 0.5 % of 50,000, rounded down
    bot.step()
    assert [r["event"] for r in log(tmp_path)].count("paper_open") == 1


@pytest.mark.parametrize("minutes", [-1, 1.1, 10, 300])
def test_never_enters_outside_the_window(tmp_path, minutes):
    bot, br = make(tmp_path, at=ENTRY + pd.Timedelta(minutes=minutes))
    bot.step()
    assert bot.state["position"] is None and bot.state["last_day"] is None


def test_waits_for_the_bar_and_for_a_fresh_price(tmp_path):
    bot, br = make(tmp_path)
    real = br.b
    br.b = real[real.index < ENTRY - pd.Timedelta(hours=1)]        # MT5 has not delivered the 19:00 bar yet
    bot.step()
    assert bot.state["position"] is None and bot.state["last_day"] is None
    br.b, br.age = real, 500
    bot.step()
    assert bot.state["position"] is None and bot.state["last_day"] is None
    br.age = 0
    bot.step()
    assert bot.state["position"]


@pytest.mark.parametrize("drift", [3.0, -3.0])
def test_stop_is_filled_at_the_real_quote_beyond_it(tmp_path, drift):
    bot, br = make(tmp_path, Br(drift))
    bot.step()
    p = dict(bot.state["position"])
    br.t += pd.Timedelta(hours=1)
    br.bid = round(p["sl"] - p["side"] * 1.0 - (0.2 if p["side"] == -1 else 0), 3)
    bot.step()
    c = [r for r in log(tmp_path) if r["event"] == "paper_close"][0]
    assert c["reason"] == "stop" and c["exit"] == pytest.approx(p["sl"] - p["side"] * 1.0)
    assert c["pnl_usd"] == pytest.approx(p["side"] * (c["exit"] - p["entry"]) * p["volume"] * 100, abs=0.01) and c["pnl_usd"] < 0
    bot.step()
    br.t = ENTRY + pd.Timedelta(seconds=30)
    bot.step()
    assert bot.state["position"] is None                           # not again on the same day


def test_closes_at_the_deadline(tmp_path):
    bot, br = make(tmp_path)
    bot.step()
    br.t = DEADLINE - pd.Timedelta(seconds=1)
    bot.step()
    assert bot.state["position"]
    br.t = DEADLINE
    bot.step()
    c = [r for r in log(tmp_path) if r["event"] == "paper_close"][0]
    assert c["reason"] == "time" and c["exit"] == br.bid


def test_an_old_price_decides_nothing(tmp_path):
    bot, br = make(tmp_path)
    bot.step()
    br.t, br.age, br.bid = DEADLINE, 500, 1.0
    bot.step()
    assert bot.state["position"]


def test_restart_keeps_the_open_trade_and_does_not_open_a_second(tmp_path):
    bot, br = make(tmp_path)
    bot.step()
    p = bot.state["position"]
    bot.close()
    bot2, _ = make(tmp_path, br)
    assert bot2.state["position"] == p
    bot2.step()
    assert [r["event"] for r in log(tmp_path)].count("paper_open") == 1


def test_second_instance_and_real_account_are_refused(tmp_path):
    bot, br = make(tmp_path)
    with pytest.raises(SystemExit, match="already running"):
        make(tmp_path)
    bot.close()
    with pytest.raises(SystemExit, match="not DEMO"):
        make(tmp_path, Br(mode="ACCOUNT_TRADE_MODE_REAL"))


def test_mt5_silence_is_survived(tmp_path):
    bot, br = make(tmp_path)
    bot.step()
    br.down = True
    t = iter(range(100))
    assert bot.run(minutes=0.1, sleep=lambda s: None, mono=lambda: next(t)) == 0
    assert bot.state["position"] and "error" in [r["event"] for r in log(tmp_path)]


def test_the_launcher_passes_no_arguments():
    text = (PATH.parents[1] / "START-PAPER-TREND.bat").read_text()
    assert "%*" not in text and text.count("paper_trend.py") == 1 and "bot.live" not in text


# ---------------------------------------------------------------- Copilot review, 2026-11-30

@pytest.mark.parametrize("off,ok", [(120, True), (-300, True)])
def test_quote_age_uses_the_server_offset(tmp_path, off, ok):
    """MT5's time_msc is server wall-clock time: UTC = time_msc - offset (the finding read it the other way round)."""
    bot, br = make(tmp_path)
    q = br.quote("XAUUSDm")
    q.update(time_msc=(br.t.timestamp() + off * 60) * 1000, server_gmt_offset_minutes=off)
    br.quote = lambda s: q
    assert (bot.quote(br.t) is not None) is ok
    q["time_msc"] = br.t.timestamp() * 1000                        # a genuinely old / wrong-zone time is refused
    assert bot.quote(br.t) is None


def test_a_failed_save_opens_nothing_and_is_tried_again(tmp_path, monkeypatch):
    bot, br = make(tmp_path)
    real = pt.replace_file

    def held(*a):
        raise PermissionError("held")
    monkeypatch.setattr(pt, "replace_file", held)
    t = iter([0, 1, 2, 100, 101])
    assert bot.run(minutes=0.1, sleep=lambda s: None, mono=lambda: next(t)) == 0       # survives
    assert bot.state["position"] is None and bot.state["last_day"] is None
    monkeypatch.setattr(pt, "replace_file", real)
    bot.step()
    assert bot.state["position"] and [r["event"] for r in log(tmp_path)].count("paper_open") == 1


def test_a_failed_save_does_not_lose_the_close(tmp_path, monkeypatch):
    bot, br = make(tmp_path)
    bot.step()
    br.t = DEADLINE
    real = pt.replace_file
    monkeypatch.setattr(pt, "replace_file", lambda *a: (_ for _ in ()).throw(PermissionError("held")))
    with pytest.raises(PermissionError):
        bot.step()
    assert bot.state["position"]
    monkeypatch.setattr(pt, "replace_file", real)
    bot.step()
    assert bot.state["position"] is None and [r["event"] for r in log(tmp_path)].count("paper_close") == 1


@pytest.mark.parametrize("spread,opens", [(0.2, True), (0.6, True), (0.61, False)])
def test_wide_spread_is_skipped_like_in_the_backtest(tmp_path, spread, opens):
    bot, br = make(tmp_path)                                       # usual spread in the bars: 200 points = 0.20
    br.quote = lambda s: {"bid": br.bid, "ask": round(br.bid + spread, 3), "time_msc": br.t.timestamp() * 1000}
    bot.step()
    assert bool(bot.state["position"]) is opens and bot.state["last_day"] == "2025-02-26"


def test_equity_must_be_positive():
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "scripts/walkforward.py", "--strategy", "trend", "--equity", "0"],
                       cwd=PATH.parents[1], capture_output=True, text=True)
    assert r.returncode == 2 and "--equity must be positive" in r.stderr


# ---------------------------------------------------------------- keep awake (owner, 2026-11-30)

def run_main(tmp_path, monkeypatch, run, awake=True):
    calls = []
    monkeypatch.setattr(pt, "keep_awake", lambda: calls.append("awake") or awake)
    monkeypatch.setattr(pt, "allow_sleep", lambda: calls.append("sleep") or True)
    monkeypatch.setattr(pt.PaperTrend, "run", lambda self, minutes=None: run(calls))
    return pt.main([], bridge=Br(), state_dir=tmp_path), calls


def test_awake_while_running_and_released_afterwards(tmp_path, monkeypatch):
    def run(calls):
        assert calls == ["awake"]
        return 0
    assert run_main(tmp_path, monkeypatch, run) == (0, ["awake", "sleep"])


@pytest.mark.parametrize("error", [KeyboardInterrupt(), BridgeError("x"), OSError("x")])
def test_released_after_ctrl_c_and_errors(tmp_path, monkeypatch, error):
    def run(calls):
        raise error
    assert run_main(tmp_path, monkeypatch, run)[1] == ["awake", "sleep"]


def test_a_refusal_is_said_loudly(tmp_path, monkeypatch, capsys):
    run_main(tmp_path, monkeypatch, lambda calls: 0, awake=False)
    assert "WARNING" in capsys.readouterr().out


@pytest.mark.skipif(__import__("os").name != "nt", reason="Windows only")
def test_windows_accepts_the_request():
    from bot.keep_awake import ES_CONTINUOUS, ES_SYSTEM_REQUIRED, allow_sleep, keep_awake, on_battery
    import ctypes
    try:
        assert keep_awake()
        f = ctypes.windll.kernel32.SetThreadExecutionState         # returns the PREVIOUS state
        f.argtypes, f.restype = [ctypes.c_uint], ctypes.c_uint
        assert f(ES_CONTINUOUS | ES_SYSTEM_REQUIRED) == ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    finally:
        assert allow_sleep()
    assert on_battery() in (True, False, None)
