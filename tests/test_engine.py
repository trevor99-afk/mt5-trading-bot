"""Hand-checked tick scenarios for the simulator and the risk engine.

Gold-like test symbol: contract 100, 2 digits. Equity 10,000 USD, risk 0.5 % = 50 USD
unless stated. 2025-01-15 is a Wednesday (flat deadline 21:45 UTC, winter time).
"""

import math

import numpy as np
import pandas as pd
import pytest

from bot.backtest.engine import Simulator
from bot.backtest.metrics import summarize
from bot.config import SymbolSpec
from bot.data.bars import build_bars
from bot.data.store import TickStore
from bot.risk.engine import RiskEngine, RiskState
from bot.strategies.base import Signal, Strategy, check_no_lookahead

SPEC = SymbolSpec("XAU", contract_size=100, digits=2, point=0.01, volume_min=0.01, volume_step=0.01,
                  volume_max=200, profit_currency="USD", margin_currency="USD")


def T(s):
    return pd.Timestamp(s, tz="UTC")


def settings(latency_ms=0, **risk):
    r = dict(risk_per_trade_pct=0.5, daily_loss_limit_pct=2.0, max_drawdown_pct=10.0, max_open_per_symbol=1,
             max_open_total=2, max_trades_per_day=6, max_leverage=30, spread_filter_mult=3.0,
             flat_buffer_min=15, friday_flat_buffer_min=30)
    r.update(risk)
    return {"account": {"currency": "USD", "commission_per_lot_side": 0.0},
            "execution": {"latency_ms": latency_ms, "max_wait_s": 60, "slippage_points": 0,
                          "random_slippage_points": 0},
            "risk": r}


def with_warmup(rows):
    """Prepend one quote 1 s before the first row: real markets always have a prior quote,
    and the simulator refuses entries after a feed outage (max_quote_age_s)."""
    t0 = pd.Timestamp(rows[0][0]) - pd.Timedelta(seconds=1)
    return [(t0.isoformat(), rows[0][1], rows[0][2])] + list(rows)


def store(rows, warm=True):
    df = pd.DataFrame(with_warmup(rows) if warm else rows, columns=["ts", "bid", "ask"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True, format="ISO8601")
    return TickStore("XAU", frame=df)


def run(rows, signals, st=None, spread_ref=None):
    sim = Simulator({"XAU": store(rows)}, {"XAU": SPEC}, st or settings(), spread_ref=spread_ref)
    return sim.run(signals)


def long(at, sl, **kw):
    return Signal("XAU", 1, T(at), sl, **kw)


def short(at, sl, **kw):
    return Signal("XAU", -1, T(at), sl, **kw)


TAIL = [("2025-01-15 21:50", 2000.0, 2000.2)]  # a tick after the flat deadline


# ---------------------------------------------------------------- fills and exits

def test_long_take_profit_at_r_multiple():
    rows = [("2025-01-15 10:00", 2000.0, 2000.2),
            ("2025-01-15 10:01", 2005.0, 2005.2),
            ("2025-01-15 10:02", 2010.6, 2010.8)] + TAIL
    res = run(rows, [long("2025-01-15 10:00", 1995.0, tp_r=2)])
    tr = res.trades.iloc[0]
    # entry at ask 2000.20; risk 5.20/oz -> 50/520 = 0.096 -> 0.09 lots; TP = 2000.2 + 10.4
    assert (tr.entry, tr.volume, tr.tp, tr.reason, tr.exit) == (2000.2, 0.09, 2010.6, "tp", 2010.6)
    assert tr.pnl == pytest.approx(10.4 * 9)
    assert tr.r == pytest.approx(2.0)


def test_stop_gapped_through_fills_at_the_gap_price():
    rows = [("2025-01-15 10:00", 2000.0, 2000.2),
            ("2025-01-15 10:01", 1996.0, 1996.2),
            ("2025-01-15 10:02", 1990.0, 1990.2)] + TAIL
    tr = run(rows, [long("2025-01-15 10:00", 1995.0, tp_r=2)]).trades.iloc[0]
    assert (tr.reason, tr.exit) == ("sl", 1990.0)          # not 1995.0
    assert tr.pnl == pytest.approx((1990.0 - 2000.2) * 9)


def test_order_of_touches_is_read_from_ticks():
    tp_first = [("2025-01-15 10:00", 2000.0, 2000.2), ("2025-01-15 10:01", 2010.6, 2010.8),
                ("2025-01-15 10:02", 1990.0, 1990.2)] + TAIL
    sl_first = [("2025-01-15 10:00", 2000.0, 2000.2), ("2025-01-15 10:01", 1990.0, 1990.2),
                ("2025-01-15 10:02", 2010.6, 2010.8)] + TAIL
    sig = [long("2025-01-15 10:00", 1995.0, tp_r=2)]
    assert run(tp_first, sig).trades.iloc[0].reason == "tp"
    assert run(sl_first, sig).trades.iloc[0].reason == "sl"


def test_short_uses_ask_for_entry_sl_and_tp():
    rows = [("2025-01-15 10:00", 2000.0, 2000.2),
            ("2025-01-15 10:01", 2004.9, 2005.0),   # ask hits SL 2005.0 (bid never does)
            ] + TAIL
    tr = run(rows, [short("2025-01-15 10:00", 2005.0, take_profit=1990.0)]).trades.iloc[0]
    assert (tr.entry, tr.reason, tr.exit) == (2000.0, "sl", 2005.0)
    # risk 5.0/oz -> 0.10 lots
    assert tr.volume == 0.1 and tr.pnl == pytest.approx(-50.0)


def test_time_exit_at_flat_deadline():
    rows = [("2025-01-15 10:00", 2000.0, 2000.2), ("2025-01-15 21:44", 2001.0, 2001.2),
            ("2025-01-15 21:46", 2002.0, 2002.2)]
    tr = run(rows, [long("2025-01-15 10:00", 1990.0)]).trades.iloc[0]
    assert (tr.reason, tr.exit, tr.exit_time) == ("time", 2002.0, T("2025-01-15 21:46"))


def test_time_exit_tick_that_gaps_through_tp_fills_at_tp_not_better():
    # Copilot review 2026-11-28: the TP limit still rests when the time-exit market order
    # arrives, so a gap through TP on that tick fills at TP (conservative), not at 2015.
    rows = [("2025-01-15 10:00", 2000.0, 2000.2), ("2025-01-15 21:44", 2001.0, 2001.2),
            ("2025-01-15 21:46", 2015.0, 2015.2)]
    tr = run(rows, [long("2025-01-15 10:00", 1990.0, take_profit=2010.0)]).trades.iloc[0]
    assert (tr.reason, tr.exit, tr.exit_time) == ("tp", 2010.0, T("2025-01-15 21:46"))


def test_latency_skips_ticks_before_the_order_arrives():
    rows = [("2025-01-15 10:00:00.100", 2000.0, 2000.2), ("2025-01-15 10:00:00.300", 2001.0, 2001.2)] + TAIL
    tr = run(rows, [long("2025-01-15 10:00", 1990.0)], settings(latency_ms=250)).trades.iloc[0]
    assert tr.entry == 2001.2 and tr.entry_time == T("2025-01-15 10:00:00.300")


# ---------------------------------------------------------------- rejections

def test_rejections():
    rows = [("2025-01-15 08:59:30", 2000.0, 2001.0), ("2025-01-15 09:59:30", 2000.0, 2001.0),
            ("2025-01-15 10:00", 2000.0, 2001.0)] + TAIL
    res = run(rows, [
        long("2025-01-15 09:00", 1990.0),                 # no tick within 60 s
        long("2025-01-15 10:00", 2000.5),                 # SL above bid: invalid stops
        long("2025-01-15 21:46", 1990.0),                 # after the flat deadline
    ])
    assert list(res.rejections["reason"]) == ["no_tick_within_max_wait", "invalid_stops", "past_flat_deadline"]
    # feed outage: last quote 30 min before the order -> no entry
    stale = run([("2025-01-15 09:30", 2000.0, 2000.2), ("2025-01-15 10:00:05", 2000.0, 2000.2)] + TAIL,
                [long("2025-01-15 10:00", 1990.0)])
    assert list(stale.rejections["reason"]) == ["stale_quotes"]
    spread = run(rows, [long("2025-01-15 10:00", 1990.0)],
                 spread_ref={"XAU": pd.Series([0.2], index=[T("2025-01-15 09:00")])})
    assert list(spread.rejections["reason"]) == ["spread"]    # 1.0 > 3 x 0.2


def test_max_open_per_symbol():
    rows = [("2025-01-15 10:00", 2000.0, 2000.2), ("2025-01-15 10:05", 2000.0, 2000.2)] + TAIL
    res = run(rows, [long("2025-01-15 10:00", 1990.0), long("2025-01-15 10:05", 1990.0)])
    assert len(res.trades) == 1 and list(res.rejections["reason"]) == ["max_open_per_symbol"]


# ---------------------------------------------------------------- risk limits

def test_daily_limit_force_closes_then_blocks_until_next_day():
    st = settings(risk_per_trade_pct=2.0, daily_loss_limit_pct=1.0)
    rows = [("2025-01-15 10:00", 2000.0, 2000.2),
            ("2025-01-15 10:01", 1997.0, 1997.2),    # -60.8 on 0.19 lots
            ("2025-01-15 10:02", 1994.0, 1994.2),    # -117.8 <= -100: daily limit
            ("2025-01-15 11:00", 1994.0, 1994.2),
            ("2025-01-15 21:50", 1994.0, 1994.2),
            ("2025-01-16 09:59:30", 1994.0, 1994.2),
            ("2025-01-16 10:00", 1994.0, 1994.2),
            ("2025-01-16 21:50", 1994.0, 1994.2)]
    res = run(rows, [long("2025-01-15 10:00", 1990.0), long("2025-01-15 11:00", 1980.0),
                     long("2025-01-16 10:00", 1980.0)], st)
    first = res.trades.iloc[0]
    assert (first.volume, first.reason, first.exit) == (0.19, "daily_limit", 1994.0)
    assert list(res.rejections["reason"]) == ["daily_limit"]
    assert len(res.trades) == 2 and res.trades.iloc[1].entry_time == T("2025-01-16 10:00")


def test_kill_switch_stops_everything():
    st = settings(risk_per_trade_pct=2.0, daily_loss_limit_pct=5.0, max_drawdown_pct=1.0)
    rows = [("2025-01-15 10:00", 2000.0, 2000.2), ("2025-01-15 10:02", 1994.0, 1994.2),
            ("2025-01-15 21:50", 1994.0, 1994.2), ("2025-01-16 10:00", 1994.0, 1994.2),
            ("2025-01-16 21:50", 1994.0, 1994.2)]
    res = run(rows, [long("2025-01-15 10:00", 1990.0), long("2025-01-16 10:00", 1980.0)], st)
    assert res.trades.iloc[0].reason == "kill_switch" and res.killed
    assert list(res.rejections["reason"]) == ["killed"]


def test_sizing_rounds_down_and_caps_leverage():
    eng = RiskEngine(settings()["risk"], "USD", RiskState(peak_equity=10_000))
    assert eng.size(SPEC, 2000.0, 1997.0, 10_000).volume == 0.16      # 50/300 = 0.1667
    # 0.10 stop -> 5 lots by risk, but 30 x 10,000 / (2000 x 100) = 1.5 lots by leverage
    assert eng.size(SPEC, 2000.0, 1999.9, 10_000).volume == 1.5
    assert eng.size(SPEC, 2000.0, 1000.0, 10_000).reason == "volume_below_min"
    with pytest.raises(ValueError):
        RiskEngine(settings(risk_per_trade_pct=3.0)["risk"], "USD", RiskState(peak_equity=1))


def test_risk_state_persists(tmp_path):
    s = RiskState(peak_equity=10_000, killed=True, killed_reason="test")
    s.save(tmp_path / "risk.json")
    assert RiskState.load(tmp_path / "risk.json") == s


def test_metrics_summary():
    rows = [("2025-01-15 10:00", 2000.0, 2000.2), ("2025-01-15 10:02", 2010.6, 2010.8)] + TAIL
    m = summarize(run(rows, [long("2025-01-15 10:00", 1995.0, tp_r=2)]))
    assert m["trades"] == 1 and m["win_rate_pct"] == 100.0 and m["net_profit"] == pytest.approx(93.6)
    assert m["profit_factor"] == math.inf and m["exit_reasons"] == {"tp": 1}


# ---------------------------------------------------------------- look-ahead guard

class _Breakout(Strategy):
    name, timeframe = "test_breakout", "5min"

    def __init__(self, cheat=False):
        super().__init__(cheat=cheat)
        self.cheat = cheat

    def generate(self, bars):
        b = bars["XAU"]
        ref = b["close"].shift(-1) if self.cheat else b["high"].shift(1)   # cheat peeks at the next bar
        hit = b["close"] > ref
        return [Signal("XAU", 1, ct, lo - 1.0) for ct, lo in zip(b.loc[hit, "close_time"], b.loc[hit, "low"])]


def test_lookahead_guard_catches_a_cheating_strategy():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2025-01-15 08:00", periods=2000, freq="15s", tz="UTC")
    px = 2000 + np.cumsum(rng.normal(0, 0.3, len(idx)))
    bars = {"XAU": build_bars(pd.DataFrame({"bid": px, "ask": px + 0.2}, index=idx), "5min")}
    cuts = list(bars["XAU"]["close_time"].iloc[10:100:7])
    check_no_lookahead(_Breakout(), bars, cuts)
    with pytest.raises(AssertionError, match="look-ahead"):
        check_no_lookahead(_Breakout(cheat=True), bars, cuts)


# ---------------------------------------------------------------- Codex review (2026-11-24) regressions

SPEC2 = SymbolSpec("XAU2", contract_size=100, digits=2, point=0.01, volume_min=0.01, volume_step=0.01,
                   volume_max=200, profit_currency="USD", margin_currency="USD")


def test_pending_order_is_not_valued_before_its_fill():
    # XAU order sent 10:00 but first tick only at 10:00:30; the last pre-entry quote (1900)
    # must not be used to value it when the XAU2 order fills at 10:00:10.
    xau = store([("2025-01-15 09:59", 1900.0, 1900.2), ("2025-01-15 10:00:30", 2000.0, 2000.2)] + TAIL)
    df2 = pd.DataFrame(with_warmup([("2025-01-15 10:00:10", 2000.0, 2000.2)] + TAIL), columns=["ts", "bid", "ask"])
    df2["ts"] = pd.to_datetime(df2["ts"], utc=True, format="ISO8601")
    sim = Simulator({"XAU": xau, "XAU2": TickStore("XAU2", frame=df2)}, {"XAU": SPEC, "XAU2": SPEC2}, settings())
    res = sim.run([long("2025-01-15 10:00", 1995.0), Signal("XAU2", 1, T("2025-01-15 10:00:10"), 1995.0)])
    b = res.trades.set_index("symbol").loc["XAU2"]
    assert b.volume == 0.09     # 50 / 520 on an untouched 10,000 equity


def test_gap_stop_on_first_tick_counts_in_mtm_drawdown():
    rows = [("2025-01-15 10:00", 2000.0, 2000.2), ("2025-01-15 10:01", 1980.0, 1980.2)] + TAIL
    res = run(rows, [long("2025-01-15 10:00", 1995.0)])
    loss = (2000.2 - 1980.0) * 9
    assert res.trades.iloc[0].pnl == pytest.approx(-loss)
    assert res.max_dd_mtm_pct == pytest.approx(100 * loss / 10_000)


def test_breach_by_an_earlier_tick_with_the_same_timestamp():
    st = settings(risk_per_trade_pct=2.0, daily_loss_limit_pct=1.0)
    rows = [("2025-01-15 10:00", 2000.0, 2000.2),
            ("2025-01-15 10:02", 1994.0, 1994.2),    # breaches -1 % ...
            ("2025-01-15 10:02", 1999.0, 1999.2),    # ... and recovers in the same millisecond
            ("2025-01-15 21:50", 1999.0, 1999.2)]
    tr = run(rows, [long("2025-01-15 10:00", 1990.0)], st).trades.iloc[0]
    assert (tr.reason, tr.exit) == ("daily_limit", 1994.0)


def test_sizing_includes_worst_case_random_slippage():
    st = settings()
    st["execution"]["random_slippage_points"] = 50          # up to 0.50 per fill
    rows = [("2025-01-15 10:00", 2000.0, 2000.2), ("2025-01-15 10:02", 2010.6, 2010.8)] + TAIL
    tr = Simulator({"XAU": store(rows)}, {"XAU": SPEC}, st, seed=1).run(
        [long("2025-01-15 10:00", 1995.0)]).trades.iloc[0]
    # risk distance <= 5.20 + 0.50 entry slip + 0.50 exit slip -> volume <= 50 / 620
    assert tr.volume <= 0.08


def test_metrics_count_no_trade_days_of_the_period():
    rows = [("2025-01-15 10:00", 2000.0, 2000.2), ("2025-01-15 10:02", 2010.6, 2010.8)] + TAIL
    sim = Simulator({"XAU": store(rows)}, {"XAU": SPEC}, settings())
    res = sim.run([long("2025-01-15 10:00", 1995.0, tp_r=2)], T("2025-01-13"), T("2025-01-25"))
    m = summarize(res)
    assert m["trading_days"] == 10 and m["trades_per_day"] == 0.1


def test_spread_stress_widens_quotes_around_mid():
    df = pd.DataFrame([("2025-01-15 10:00", 2000.0, 2000.2)], columns=["ts", "bid", "ask"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    st = TickStore("XAU", frame=df, spread_mult=1.5)
    _, bid, ask = st.slice(0, 2**62)
    assert bid[0] == pytest.approx(1999.95) and ask[0] == pytest.approx(2000.25)
    with pytest.raises(ValueError):
        TickStore("XAU", frame=df, spread_mult=0.5)


# ---------------------------------------------------------------- Copilot review (2026-11-24) regressions

def test_tickstore_accepts_an_unnamed_datetime_index():
    idx = pd.DatetimeIndex([T("2025-01-15 10:00"), T("2025-01-15 10:01")])
    st = TickStore("XAU", frame=pd.DataFrame({"bid": [1.0, 2.0], "ask": [1.1, 2.1]}, index=idx))
    ts, bid, _ = st.slice(0, 2**62)
    assert len(ts) == 2 and bid[1] == 2.0


def test_metrics_without_trades_still_report_the_period():
    rows = [("2025-01-15 10:00", 2000.0, 2000.2)] + TAIL
    res = Simulator({"XAU": store(rows)}, {"XAU": SPEC}, settings()).run([], T("2025-01-13"), T("2025-01-25"))
    m = summarize(res)
    assert m["trades"] == 0 and m["trading_days"] == 10 and m["trades_per_day"] == 0.0


def test_quote_gap_is_measured_over_the_actual_holding_period():
    # daily limit closes at 10:02; a 3-hour quote gap AFTER that must not be reported
    st = settings(risk_per_trade_pct=2.0, daily_loss_limit_pct=1.0)
    rows = [("2025-01-15 10:00", 2000.0, 2000.2), ("2025-01-15 10:01", 1999.0, 1999.2),
            ("2025-01-15 10:02", 1994.0, 1994.2), ("2025-01-15 13:30", 1994.0, 1994.2),
            ("2025-01-15 21:50", 1994.0, 1994.2)]
    # SL 1990 -> 0.19 lots; at 1994 the loss is 117.8 > 100 (1 %) -> daily limit
    tr = run(rows, [long("2025-01-15 10:00", 1990.0)], st).trades.iloc[0]
    assert tr.reason == "daily_limit" and tr.max_gap_s == pytest.approx(60.0)
