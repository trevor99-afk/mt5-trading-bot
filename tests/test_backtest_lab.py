import http.client
import inspect
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bot.backtest import runner
from bot.backtest.engine import BacktestResult
from bot.config import load_settings, load_symbols
from bot.data.bars import build_bars
from bot.data.store import TickStore
from bot.sessions import trading_days_of
from bot.strategies.orb import OpeningRangeBreakout
from bot.strategies.pivot import DailyPivot
from bot.strategies.pullback import TrendPullback
from bot.validation.trial_log import load_trials
from scripts import backtest_lab as lab

ROOT = Path(__file__).resolve().parents[1]
SETTINGS, SYMBOLS = load_settings(), load_symbols()
OK = {"strategy": "orb", "symbol": "XAUUSDm", "session": "london", "start": "2024-01-01", "end": "2024-07-01"}


def parse(**kw):
    return lab.parse_request({**OK, **kw}, SETTINGS, SYMBOLS)


def ts(s):
    return pd.Timestamp(s, tz="UTC")


def fake_result(exit_time="2024-01-02 12:00", pnl=(50.0,)):
    rows, eq = [], 10_000.0
    for p in pnl:
        eq += p
        rows.append({"symbol": "XAUUSDm", "side": 1, "tag": "t", "signal_time": ts("2024-01-02 09:00"),
                     "entry_time": ts("2024-01-02 09:00:01"), "entry": 2000.0, "volume": 0.1, "sl": 1995.0,
                     "tp": None, "exit_time": ts(exit_time), "exit": 2005.0, "reason": "time",
                     "commission": 0.0, "pnl": p, "risk": 50.0, "r": p / 50.0, "equity_after": eq,
                     "max_gap_s": 1.0})
    rej = pd.DataFrame(columns=["time", "symbol", "side", "tag", "reason", "at"])
    return BacktestResult(pd.DataFrame(rows), rej, pd.DataFrame(), 10_000.0, eq, 0.5, False, "")


class FakeBacktest:
    def __init__(self, result=None, summary=None, error=None, gate=None):
        self.calls, self.result, self.error, self.gate = [], result or fake_result(), error, gate
        self.summary = summary or {"trades": 1, "net_profit": 50.0, "profit_factor": float("inf"),
                                   "sharpe_daily_ann": float("nan"), "rejections": {"spread": np.int64(2)}}

    def __call__(self, strategy, symbols, start, end, **kw):
        self.calls.append((strategy, symbols, start, end, kw))
        if self.gate:
            assert self.gate.wait(10)
        if self.error:
            raise self.error
        return self.result, self.summary


def make_lab(tmp_path, bt=None, **kw):
    return lab.Lab(SETTINGS, SYMBOLS, bt or FakeBacktest(), tmp_path / "trials.jsonl",
                   check=lambda *a: None, **kw)


def wait(box, rid):
    for _ in range(500):
        s = box.status(rid)
        if s["status"] != "running":
            return s
        time.sleep(0.01)
    raise AssertionError("run did not finish")


# ------------------------------------------------------------------ holdout
@pytest.mark.parametrize("end", ["2026-05-02", "2026-10-31", "2027-01-01"])
def test_holdout_is_refused_for_runs(end):
    with pytest.raises(lab.LabError, match="holdout"):
        parse(end=end)


def test_last_allowed_end_is_the_holdout_start():
    assert parse(end="2026-05-01")["end"] == "2026-05-01"


@pytest.mark.parametrize("end", ["2026-04-30T23:59:59-12:00", "2026-5-1", "20260430", "2026-04-31", "", None, 5,
                                 ["2026-04-30"], "２０２６-04-30"])
def test_only_plain_dates_are_accepted(end):
    with pytest.raises(lab.LabError):
        parse(end=end)


def test_holdout_also_limits_chart_bars():
    seen = []

    def load(symbol, tf, a, b):
        seen.append((a, b))
        idx = pd.date_range(a, b, freq="5min", inclusive="left", name="open_time")
        return pd.DataFrame({c: 1.0 for c in ("open", "high", "low", "close")}, index=idx)

    limit = ts("2026-05-01")
    for tf in lab.TF:
        out = lab.chart_bars("XAUUSDm", tf, ts("2026-04-28").timestamp(), ts("2026-05-20").timestamp(),
                             SETTINGS, load, lambda *a: None)
        assert out["bars"] and max(r[0] for r in out["bars"]) < limit.timestamp()
    assert all(b <= limit for _, b in seen)
    n = len(seen)
    out = lab.chart_bars("XAUUSDm", "1h", ts("2026-06-01").timestamp(), ts("2026-06-02").timestamp(),
                         SETTINGS, load, lambda *a: None)
    assert out["bars"] == [] and len(seen) == n           # holdout data is not even read


def test_a_trade_closing_in_the_holdout_is_not_shown_or_logged(tmp_path):
    bt = FakeBacktest(fake_result(exit_time="2026-05-01 00:00:00"))
    with pytest.raises(RuntimeError, match="holdout"):
        lab.execute(parse(end="2026-05-01"), SETTINGS, bt, tmp_path / "t.jsonl")
    assert not (tmp_path / "t.jsonl").exists()


def test_the_engine_is_given_no_holdout_ticks(tmp_path):
    bt = FakeBacktest()
    lab.execute(parse(end="2026-05-01"), SETTINGS, bt, tmp_path / "t.jsonl")
    assert bt.calls[0][4]["tick_end"] == ts("2026-05-01")


def test_holdout_limit_follows_settings():
    s = {**SETTINGS, "validation": {**SETTINGS["validation"], "holdout_start": "2025-01-01"}}
    with pytest.raises(lab.LabError, match="holdout"):
        lab.parse_request({**OK, "end": "2025-01-02"}, s, SYMBOLS)


# ------------------------------------------------------------------ input checks
@pytest.mark.parametrize("change", [
    {"strategy": "scalp"}, {"strategy": ["orb"]}, {"symbol": "BTCUSDm"}, {"symbol": ["XAUUSDm"]},
    {"symbol": "../XAUUSDm"}, {"session": "tokyo"}, {"mode": "fade"}, {"start": "2020-12-31"},
    {"start": "2024-07-01"}, {"risk_pct": 2.01}, {"risk_pct": 0}, {"risk_pct": float("nan")},
    {"risk_pct": True}, {"risk_pct": "1"}, {"equity": float("inf")}, {"equity": 10**400},
    {"spread_mult": 0.5}, {"latency_ms": 0}, {"latency_ms": 250.5}, {"slippage_points": -1},
    {"kill_switch": 0}, {"unknown": 1}, {"params": []}, {"params": None}, {"params": {"nope": 1}},
    {"params": {"tp_r": 0}}, {"params": {"range_minutes": 17}}, {"params": {"range_minutes": 30.5}},
    {"params": {"stop": "none"}}, {"params": {"lookback_days": 0}},
    {"params": {"min_width_ratio": 3.0, "max_width_ratio": 2.0}},
])
def test_bad_requests_are_refused(change):
    with pytest.raises(lab.LabError):
        parse(**change)


@pytest.mark.parametrize("body", [None, [], "x", 1])
def test_request_must_be_an_object(body):
    with pytest.raises(lab.LabError):
        lab.parse_request(body, SETTINGS, SYMBOLS)


def test_pivot_needs_a_mode():
    with pytest.raises(lab.LabError, match="mode"):
        parse(strategy="pivot")
    assert parse(strategy="pivot", mode="fade")["mode"] == "fade"


def test_missing_months_are_reported_including_warmup(tmp_path):
    d = tmp_path / "XAUUSDm"
    d.mkdir()
    (d / "2024-02.parquet").touch()
    lab.check_months("XAUUSDm", "2024-02-01", "2024-03-01", tmp_path)
    with pytest.raises(lab.LabError, match="2024-01"):
        lab.check_months("XAUUSDm", "2024-01-31", "2024-03-01", tmp_path)


@pytest.mark.parametrize("name,cls", [("orb", OpeningRangeBreakout), ("pullback", TrendPullback),
                                      ("pivot", DailyPivot)])
def test_parameter_list_matches_the_strategy(name, cls):
    spec, sig = lab.STRATEGIES[name], inspect.signature(cls.__init__).parameters
    fixed = {"self", "symbols", "session", "timeframe", "mode", "htf"}
    assert set(spec["params"]) == set(sig) - fixed
    assert spec["log_name"] == cls.name
    for k, p in spec["params"].items():
        assert p["default"] == sig[k].default, k
    parse(strategy=name, mode=spec["modes"][0] if spec["modes"] else None)


# ------------------------------------------------------------------ running and logging
def test_settings_reach_the_engine_and_the_shared_ones_stay_untouched(tmp_path):
    bt, before = FakeBacktest(), json.dumps(SETTINGS, default=str)
    req = parse(risk_pct=1.0, spread_mult=1.5, latency_ms=500, slippage_points=3, kill_switch=False,
                equity=500, params={"tp_r": 2.0, "stop": "mid"})
    lab.execute(req, SETTINGS, bt, tmp_path / "t.jsonl")
    strategy, symbols, start, end, kw = bt.calls[0]
    assert symbols == ["XAUUSDm"] and (start, end) == (ts("2024-01-01"), ts("2024-07-01"))
    assert strategy.p["tp_r"] == 2.0 and strategy.p["stop"] == "mid" and strategy.p["session"] == "london"
    assert kw["equity"] == 500
    s = kw["settings"]
    assert s["risk"]["risk_per_trade_pct"] == 1.0 and s["risk"]["max_drawdown_pct"] == 100.0
    ex = s["execution"]
    assert (ex["spread_mult"], ex["latency_ms"], ex["slippage_points"]) == (1.5, 500, 3)
    assert json.dumps(SETTINGS, default=str) == before


def test_kill_switch_on_keeps_the_live_limit(tmp_path):
    bt = FakeBacktest()
    lab.execute(parse(), SETTINGS, bt, tmp_path / "t.jsonl")
    risk = bt.calls[0][4]["settings"]["risk"]
    assert risk["max_drawdown_pct"] == SETTINGS["risk"]["max_drawdown_pct"]


def test_every_run_is_logged_once_and_the_identical_run_is_reused(tmp_path):
    bt = FakeBacktest()
    box = make_lab(tmp_path, bt)
    a = box.submit(OK)
    result = wait(box, a["id"])["result"]
    b = box.submit({**OK, "params": {"tp_r": 1.5}})        # same run, default spelled out
    assert b == {"id": a["id"], "status": "done"}
    log = load_trials(tmp_path / "trials.jsonl")
    assert len(log) == 1 and len(bt.calls) == 1 and result["log_count"] == 1
    assert log[0]["role"] == "explore" and log[0]["strategy"]["name"] == "orb"
    assert log[0]["settings_overrides"]["tool"] == "backtest_lab"
    c = box.submit({**OK, "params": {"tp_r": 2.0}})
    assert c["id"] != a["id"]
    wait(box, c["id"])
    assert len(load_trials(tmp_path / "trials.jsonl")) == 2


def test_identical_run_is_recorded_once_after_restart_eviction_or_in_a_second_lab(tmp_path, monkeypatch):
    path = tmp_path / "trials.jsonl"
    first, second = make_lab(tmp_path), make_lab(tmp_path)
    ids = [wait(box, box.submit(OK)["id"])["id"] for box in (first, second)]
    assert ids[0] == ids[1] and len(load_trials(path)) == 1
    assert load_trials(path)[0]["run_id"] == ids[0]
    monkeypatch.setattr(lab, "MAX_RESULTS", 1)
    wait(first, first.submit({**OK, "params": {"tp_r": 3.0}})["id"])       # evicts the first result
    assert ids[0] not in first.results
    assert wait(first, first.submit(OK)["id"])["status"] == "done"
    assert len(load_trials(path)) == 2


def test_other_code_or_settings_are_a_new_run(monkeypatch):
    req = parse()
    a = lab.run_key(req, SETTINGS)
    other = json.loads(json.dumps(SETTINGS, default=str))
    other["risk"]["daily_loss_limit_pct"] = 1.0
    assert lab.run_key(req, other) != a
    monkeypatch.setattr(lab, "CODE", "x" * 64)
    assert lab.run_key(req, SETTINGS) != a


def test_log_names_the_loaded_code_and_the_page_is_told_when_disk_differs(tmp_path, monkeypatch):
    monkeypatch.setattr(lab, "code_fingerprint", lambda: lab.CODE)
    r = lab.execute(parse(), SETTINGS, FakeBacktest(), tmp_path / "a.jsonl")
    assert r["code_changed"] is False
    monkeypatch.setattr(lab, "code_fingerprint", lambda: "edited")
    monkeypatch.setattr("bot.validation.trial_log.code_fingerprint", lambda root=None: "edited")
    r = lab.execute(parse(), SETTINGS, FakeBacktest(), tmp_path / "b.jsonl")
    assert r["code_changed"] is True
    assert load_trials(tmp_path / "b.jsonl")[0]["code_fingerprint"] == lab.CODE


# ------------------------------------------------------------------ against the real engine
def walk_ticks(start, end, seed):
    """Random-walk gold ticks, one every 10 s, closed on weekends and 17:00-18:00 New York."""
    idx = pd.date_range(start, end, freq="10s", tz="UTC", inclusive="left")
    ny = idx.tz_convert("America/New_York")
    wd, h = ny.day_of_week, ny.hour
    closed = (wd == 5) | ((wd == 4) & (h >= 17)) | ((wd == 6) & (h < 18)) | (h == 17)
    idx = idx[~closed]
    rng = np.random.default_rng(seed)
    bid = np.round(2000 + np.cumsum(rng.normal(0, 0.12, len(idx))), 3)
    return pd.DataFrame({"bid": bid, "ask": np.round(bid + rng.uniform(0.1, 0.3, len(idx)), 3)}, index=idx)


@pytest.fixture
def tick_world(monkeypatch):
    """Point the real runner at in-memory ticks."""
    def use(ticks):
        cache = {}

        def load(symbol, tf, a, b, **kw):
            if tf not in cache:
                cache[tf] = build_bars(ticks, tf)
            bars = cache[tf]
            return bars[(bars.index >= runner.utc(a)) & (bars.index < runner.utc(b))]
        monkeypatch.setattr(runner, "load_bars", load)
        monkeypatch.setattr(runner, "TickStore", lambda s, **kw: TickStore(s, frame=ticks, **kw))
    return use


CASES = [("orb", None, {"lookback_days": 3, "range_minutes": 15, "min_width_ratio": 0.0, "max_width_ratio": 100.0}),
         ("pullback", None, {"htf_ema": 10}), ("pivot", "fade", {}), ("pivot", "breakout", {})]
COSTS = {"spread_mult": 2.0, "latency_ms": 3000, "slippage_points": 50, "risk_pct": 1.5, "equity": 50_000,
         "kill_switch": False}


@pytest.mark.parametrize("name,mode,params", CASES)
@pytest.mark.parametrize("extra", [{}, COSTS])
def test_lab_result_equals_the_real_engine(tick_world, tmp_path, name, mode, params, extra):
    tick_world(walk_ticks("2024-01-15", "2024-04-01", 7))
    req = parse(strategy=name, mode=mode, params=params, start="2024-02-12", end="2024-04-01", **extra)
    got = lab.execute(req, SETTINGS, log_path=tmp_path / "t.jsonl")      # default backtest_fn: the real runner
    s = load_settings()
    if extra:
        s["execution"].update(spread_mult=2.0, latency_ms=3000, slippage_points=50)
        s["risk"].update(risk_per_trade_pct=1.5, max_drawdown_pct=100.0)
    cls = {"orb": OpeningRangeBreakout, "pullback": TrendPullback, "pivot": DailyPivot}[name]
    strategy = cls(symbols=["XAUUSDm"], session="london", **params, **({"mode": mode} if mode else {}))
    res, summary = runner.backtest(strategy, ["XAUUSDm"], "2024-02-12", "2024-04-01",
                                   equity=extra.get("equity", 10_000.0), settings=s)
    assert len(res.trades) >= 5
    for key in ("trades", "net_profit", "profit_factor", "max_dd_mtm_pct", "win_rate_pct", "avg_r", "rejections"):
        assert got["summary"][key] == summary[key], key
    assert len(got["trades"]) == len(res.trades)
    for a, b in zip(got["trades"], res.trades.to_dict("records")):
        for k in ("side", "entry", "volume", "sl", "exit", "reason", "pnl", "r", "equity_after"):
            assert a[k] == b[k], k
        assert a["entry_time"] == b["entry_time"].timestamp() and a["exit_time"] == b["exit_time"].timestamp()


def test_a_trade_that_could_only_close_with_holdout_ticks_fails(tick_world, tmp_path):
    ticks = walk_ticks("2026-03-01", "2026-05-06", 7)
    gap = (ticks.index >= ts("2026-04-30 14:00")) & (ticks.index < ts("2026-05-01"))    # quotes return in the holdout
    tick_world(ticks[~gap])
    params, seen = {"htf_ema": 10, "tp_r": 20.0, "atr_buffer": 10.0}, False
    for session in lab.SESSIONS:
        free, _ = runner.backtest(TrendPullback(symbols=["XAUUSDm"], session=session, **params), ["XAUUSDm"],
                                  "2026-04-13", "2026-05-01", settings=load_settings())
        if not (free.trades["exit_time"] >= ts("2026-05-01")).any():
            continue
        seen = True                                        # without the limit this run uses holdout ticks
        req = parse(strategy="pullback", session=session, params=params, start="2026-04-13", end="2026-05-01")
        with pytest.raises(RuntimeError, match="no tick to exit"):
            lab.execute(req, SETTINGS, log_path=tmp_path / "t.jsonl")
    assert seen, "the scenario needs a trade whose exit falls in the holdout"
    assert load_trials(tmp_path / "t.jsonl") == []


def test_no_log_no_result(tmp_path):
    (tmp_path / "trials.jsonl").mkdir()                    # the log cannot be written
    box = make_lab(tmp_path)
    s = wait(box, box.submit(OK)["id"])
    assert s["status"] == "error" and "result" not in s and not box.results


def test_engine_error_is_reported_and_the_next_run_works(tmp_path):
    bt = FakeBacktest(error=RuntimeError("no tick to exit"))
    box = make_lab(tmp_path, bt)
    s = wait(box, box.submit(OK)["id"])
    assert s["status"] == "error" and "no tick to exit" in s["error"]
    assert load_trials(tmp_path / "trials.jsonl") == []
    bt.error = None
    assert wait(box, box.submit(OK)["id"])["status"] == "done"


def test_only_one_run_at_a_time(tmp_path):
    gate = threading.Event()
    box = make_lab(tmp_path, FakeBacktest(gate=gate))
    a = box.submit(OK)
    assert box.submit(OK) == {"id": a["id"], "status": "running"}
    with pytest.raises(lab.LabError, match="still running"):
        box.submit({**OK, "session": "new_york"})
    gate.set()
    assert wait(box, a["id"])["status"] == "done"


def test_unknown_run_id(tmp_path):
    box = make_lab(tmp_path)
    for rid in ("", "nope"):
        with pytest.raises(lab.LabError, match="unknown run"):
            box.status(rid)


def test_result_is_valid_json_without_nan_or_infinity(tmp_path):
    r = lab.execute(parse(), SETTINGS, FakeBacktest(), tmp_path / "t.jsonl")
    back = json.loads(json.dumps(r, allow_nan=False))
    assert back["summary"]["profit_factor"] is None and back["summary"]["no_losing_trades"] is True
    assert back["summary"]["rejections"] == {"spread": 2}
    t = back["trades"][0]
    assert t["tp"] is None and t["entry_time"] == ts("2024-01-02 09:00:01").timestamp()


def test_no_trades(tmp_path):
    empty = fake_result(pnl=())
    r = lab.execute(parse(), SETTINGS, FakeBacktest(empty, {"trades": 0}), tmp_path / "t.jsonl")
    assert r["trades"] == [] and r["by_year"] == [] and r["summary"]["no_losing_trades"] is False
    assert lab.trades_csv(r).count("\n") == 1


def test_trades_csv(tmp_path):
    r = lab.execute(parse(), SETTINGS, FakeBacktest(fake_result(pnl=(50.0, -20.0))), tmp_path / "t.jsonl")
    lines = lab.trades_csv(r).strip().split("\n")
    assert len(lines) == 3 and lines[1].startswith("1,XAUUSDm,1,2024-01-02T09:00:00+00:00")
    assert r["by_year"] == [{"year": 2024, "trades": 2, "pnl": 30.0, "win_rate_pct": 50.0}]


def test_trades_held_through_a_quote_gap_are_counted(tmp_path):
    res = fake_result(pnl=(50.0, -20.0, 10.0))
    res.trades.loc[1, "max_gap_s"] = lab.GAP_S + 1
    res.trades.loc[2, "max_gap_s"] = float(lab.GAP_S)
    r = lab.execute(parse(), SETTINGS, FakeBacktest(res), tmp_path / "t.jsonl")
    assert r["gap_trades"] == 1 and r["gap_limit_s"] == lab.GAP_S


def test_exit_after_rollover_belongs_to_the_next_trading_day(tmp_path):
    r = lab.execute(parse(), SETTINGS, FakeBacktest(fake_result(exit_time="2024-01-02 22:30")), tmp_path / "t.jsonl")
    t = r["trades"][0]
    assert (t["entry_day"], t["exit_day"]) == (ts("2024-01-02").timestamp(), ts("2024-01-03").timestamp())


# ------------------------------------------------------------------ chart bars
def ticks(start, hours, seed=1):
    rng = np.random.default_rng(seed)
    n = int(hours * 720)                                  # one tick every 5 seconds
    idx = pd.date_range(start, periods=n, freq="5s", tz="UTC")
    bid = 2000 + np.cumsum(rng.normal(0, 0.05, n))
    return pd.DataFrame({"bid": bid, "ask": bid + 0.2}, index=idx)


@pytest.mark.parametrize("tf", ["15m", "1h", "4h"])
def test_resampled_bars_equal_bars_built_from_ticks(tf):
    t = ticks("2024-01-02 00:00", 24)
    want = build_bars(t, lab.TF[tf])[["open", "high", "low", "close"]]
    got = lab.resample(build_bars(t, "5min"), tf)
    pd.testing.assert_frame_equal(got, want, check_names=False, check_freq=False)


def test_daily_bars_are_complete_new_york_trading_days():
    t = ticks("2024-03-06 00:00", 7 * 24)                 # crosses the US clock change
    b5 = build_bars(t, "5min")
    out = lab.chart_bars("XAUUSDm", "1D", ts("2024-03-08").timestamp(), ts("2024-03-12").timestamp(), SETTINGS,
                         lambda sym, tf, a, b: b5[(b5.index >= a) & (b5.index < b)], lambda *a: None)
    days = np.asarray(trading_days_of(t.index))
    assert [pd.Timestamp(r[0], unit="s").date() for r in out["bars"]] == \
        [d.date() for d in pd.date_range("2024-03-08", "2024-03-11")]
    for r in out["bars"]:
        bid = t["bid"].to_numpy()[days == pd.Timestamp(r[0], unit="s").date()]
        assert r[1:] == pytest.approx([bid[0], bid.max(), bid.min(), bid[-1]])


def test_unaligned_chart_window_never_returns_partial_bars():
    b5 = build_bars(ticks("2024-01-02 00:00", 24), "5min")
    full = lab.resample(b5, "1h")
    out = lab.chart_bars("XAUUSDm", "1h", ts("2024-01-02 03:20").timestamp(), ts("2024-01-02 06:10").timestamp(),
                         SETTINGS, lambda sym, tf, a, b: b5[(b5.index >= a) & (b5.index < b)], lambda *a: None)
    assert [pd.Timestamp(r[0], unit="s").hour for r in out["bars"]] == [3, 4, 5, 6]
    for r in out["bars"]:
        assert r[1:] == pytest.approx(full.loc[pd.Timestamp(r[0], unit="s", tz="UTC")].tolist())


@pytest.mark.parametrize("args", [("XAUUSDm", "2m", 0, 1), ("../x", "1h", 0, 1), ("XAUUSDm", "1h", float("nan"), 1),
                                  ("XAUUSDm", "1h", 0, float("inf")),
                                  ("XAUUSDm", "1m", 1_704_067_200, 1_735_689_600)])
def test_bad_chart_requests(args):
    with pytest.raises(lab.LabError):
        lab.chart_bars(*args, SETTINGS, lambda *a: pytest.fail("must not load"), lambda *a: None)


# ------------------------------------------------------------------ HTTP
@pytest.fixture
def web(tmp_path):
    box = make_lab(tmp_path)
    server = lab.make_server(box, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def call(method, path, body=None, headers=None, host=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        h = {"Host": host or f"127.0.0.1:{port}", **(headers or {})}
        c.request(method, path, body, h)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data, r

    call.port, call.box, call.server = port, box, server
    yield call
    server.shutdown()
    server.server_close()


JSON = {"Content-Type": "application/json"}


def test_http_round_trip(web):
    status, data, r = web("GET", "/")
    assert status == 200 and b"Backtest lab" in data
    assert "default-src 'none'" in r.headers["Content-Security-Policy"]
    for path in lab.STATIC:
        assert web("GET", path)[0] == 200
    assert json.loads(web("GET", "/api/meta")[1])["limit"] == "2026-05-01"
    origin = {"Origin": f"http://127.0.0.1:{web.port}"}
    status, data, _ = web("POST", "/api/run", json.dumps(OK), {**JSON, **origin})
    assert status == 200
    rid = json.loads(data)["id"]
    wait(web.box, rid)
    status, data, _ = web("GET", f"/api/run?id={rid}")
    assert json.loads(data)["result"]["trades"][0]["pnl"] == 50.0
    assert web("GET", f"/api/trades.csv?id={rid}")[1].startswith(b"n,symbol,side")


def test_listens_on_this_pc_only(web):
    assert web.server.server_address[0] == "127.0.0.1"
    assert lab.Server.allow_reuse_address is False


@pytest.mark.parametrize("host", ["evil.example", "127.0.0.1", "127.0.0.1:1", "127.0.0.1.evil.example:8765"])
def test_wrong_host_is_refused(web, host):
    assert web("GET", "/api/meta", host=host)[0] == 403
    assert web("POST", "/api/run", json.dumps(OK), JSON, host=host)[0] == 403
    assert not web.box.results and web.box.running is None


@pytest.mark.parametrize("origin", ["https://evil.example", "null", "http://127.0.0.1:1", ""])
def test_other_sites_are_refused(web, origin):
    assert web("POST", "/api/run", json.dumps(OK), {**JSON, "Origin": origin})[0] == 403
    assert not web.box.results and web.box.running is None


def test_form_posts_and_bad_bodies_are_refused(web):
    assert web("POST", "/api/run", json.dumps(OK), {"Content-Type": "text/plain"})[0] == 415
    assert web("POST", "/api/run", "{", JSON)[0] == 400
    assert web("POST", "/api/run", "", JSON)[0] == 400
    assert web("POST", "/api/run", "[" * 60_000, JSON)[0] == 400
    # valid JSON, only too long: without the size check it would run
    status, data, _ = web("POST", "/api/run", json.dumps(OK) + " " * lab.MAX_BODY, JSON)
    assert status == 400 and b"too large" in data
    assert web("POST", "/api/other", "{}", JSON)[0] == 404
    assert not web.box.results and web.box.running is None


@pytest.mark.parametrize("path", ["/../config/settings.toml", "/..%2f..%2fconfig%2fsettings.toml", "/app.js/",
                                  "/vendor/../../backtest_lab.py", "/C:/Windows/win.ini", "//x/y", "/secrets"])
def test_only_listed_files_are_served(web, path):
    assert web("GET", path)[0] == 404


@pytest.mark.parametrize("path", ["/api/run?id=", "/api/trades.csv?id=x", "/api/bars?symbol=XAUUSDm&tf=1h",
                                  "/api/bars?symbol=XAUUSDm&tf=1h&from=nan&to=1",
                                  "/api/bars?symbol=..%2f&tf=1h&from=1&to=2"])
def test_bad_queries_get_a_clear_error(web, path):
    status, data, _ = web("GET", path)
    assert status == 400 and json.loads(data)["error"]


# ------------------------------------------------------------------ safety
def test_lab_never_loads_live_trading_code():
    code = ("import sys; import scripts.backtest_lab; "
            "bad = [m for m in sys.modules if m.startswith(('bot.live', 'bot.mt5', 'bot.mcp', 'MetaTrader5'))]; "
            "sys.exit(repr(bad) if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr


def test_page_has_no_outside_requests_and_no_html_injection():
    html = (lab.ASSETS / "index.html").read_text(encoding="utf-8")
    js = (lab.ASSETS / "app.js").read_text(encoding="utf-8")
    assert 'src="http' not in html and 'rel="stylesheet" href="http' not in html
    for word in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "http://", "https://"):
        assert word not in js, word
    # attribution required by the chart library's licence
    assert "TradingView Lightweight Charts™" in html and "https://www.tradingview.com/" in html
