"""Gold (XAUUSDm) tests with the real symbol spec, plus real-data checks.

Unit tests use config/symbols.toml's XAUUSDm spec (100 oz per lot, 3 digits) and
realistic Exness Standard quotes (spread ~0.160 USD, as seen in the January 2025 archive).
Every expected number is worked out by hand in the comments.

Real-data tests run on the cached Exness ticks and are skipped when a month is not
downloaded yet (python -m bot.data.exness_ticks --symbols XAUUSDm --start ... --end ...).
"""

from datetime import date

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from bot.backtest.engine import Simulator
from bot.config import load_settings, load_symbols
from bot.data.bars import build_bars
from bot.data.exness_ticks import DEFAULT_CACHE, parquet_path
from bot.data.store import TickStore
from bot.risk.engine import RiskEngine, RiskState
from bot.sessions import flat_deadline_utc, trading_day_of
from bot.strategies.base import Signal, check_no_lookahead
from bot.strategies.orb import OpeningRangeBreakout

SPECS = load_symbols()
GOLD = SPECS["XAUUSDm"]
EUR = SPECS["EURUSDm"]


def T(s):
    return pd.Timestamp(s, tz="UTC")


def risk_engine(**over):
    cfg = dict(load_settings()["risk"])
    cfg.update(over)
    return RiskEngine(cfg, "USD", RiskState(peak_equity=10_000))


def settings(latency_ms=0):
    s = load_settings()
    s["execution"].update(latency_ms=latency_ms, slippage_points=0, random_slippage_points=0, spread_mult=1.0)
    return s


def gold_store(rows, spread_mult=1.0):
    t0 = pd.Timestamp(rows[0][0]) - pd.Timedelta(seconds=1)       # a prior quote, as in real markets
    df = pd.DataFrame([(t0.isoformat(), rows[0][1], rows[0][2])] + list(rows), columns=["ts", "bid", "ask"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True, format="ISO8601")
    return TickStore("XAUUSDm", frame=df, spread_mult=spread_mult)


def run_gold(rows, signals, latency_ms=0, spread_mult=1.0):
    sim = Simulator({"XAUUSDm": gold_store(rows, spread_mult)}, SPECS, settings(latency_ms))
    return sim.run(signals)


# ---------------------------------------------------------------- spec + sizing

def test_gold_spec_matches_exness_standard_defaults():
    assert (GOLD.contract_size, GOLD.digits, GOLD.point) == (100, 3, 0.001)
    assert (GOLD.volume_min, GOLD.volume_step, GOLD.profit_currency) == (0.01, 0.01, "USD")
    assert not GOLD.verified   # must be confirmed against the owner's MT5 symbol spec (M2b)


def test_gold_sizing_risks_half_a_percent():
    eng = risk_engine()
    # entry 2650.339, SL 2645.000 -> 5.339 USD/oz x 100 oz = 533.90 USD per lot
    # budget 0.5 % of 10,000 = 50 USD -> 0.0936 lots -> rounded DOWN to 0.09
    res = eng.size(GOLD, 2650.339, 2645.000, 10_000)
    assert res.volume == 0.09
    assert res.risk_amount == pytest.approx(0.09 * 533.9)        # 48.05 USD <= 50
    assert res.risk_amount <= 50


def test_gold_leverage_cap():
    eng = risk_engine()
    # a 0.30 stop would allow 1.66 lots by risk, but 30 x 10,000 / (2650 x 100) = 1.132 lots
    assert eng.size(GOLD, 2650.0, 2649.7, 10_000).volume == 1.13
    # an open 1.00-lot gold position (265,000 notional) leaves room for only 0.13 lots
    assert eng.size(GOLD, 2650.0, 2649.7, 10_000, open_notional=265_000).volume == 0.13


def test_eurusd_sizing_for_comparison():
    eng = risk_engine()
    # 1.03757 -> 1.03500 = 0.00257 x 100,000 = 257 USD per lot -> 50/257 = 0.1945 -> 0.19
    assert eng.size(EUR, 1.03757, 1.03500, 10_000).volume == 0.19
    # leverage: 30 x 10,000 / (1.0375 x 100,000) = 2.89 lots
    assert eng.size(EUR, 1.0375, 1.03745, 10_000).volume == 2.89


# ---------------------------------------------------------------- simulated gold trades

QUOTES = [  # Exness Standard gold: 0.160 spread
    ("2025-01-15 10:00:00.000", 2625.179, 2625.339),
    ("2025-01-15 10:03:12.152", 2628.500, 2628.660),
    ("2025-01-15 10:07:45.601", 2636.100, 2636.260),   # bid 2636.100 >= TP 2636.017
    ("2025-01-15 21:50:00.000", 2630.000, 2630.160),
]


def test_gold_long_tp_pnl_is_100_usd_per_dollar_per_lot():
    sig = Signal("XAUUSDm", 1, T("2025-01-15 10:00"), 2620.0, tp_r=2)
    tr = run_gold(QUOTES, [sig]).trades.iloc[0]
    # entry at ask 2625.339; risk 5.339 -> 0.09 lots; TP = 2625.339 + 10.678 = 2636.017
    assert tr.entry == 2625.339 and tr.volume == 0.09 and tr.tp == 2636.017
    assert (tr.reason, tr.exit) == ("tp", 2636.017)
    assert tr.pnl == pytest.approx(10.678 * 0.09 * 100)            # 96.10 USD
    assert tr.r == pytest.approx(2.0)


def test_gold_stop_is_rounded_to_3_digits():
    sig = Signal("XAUUSDm", 1, T("2025-01-15 10:00"), 2620.12345)
    tr = run_gold(QUOTES, [sig]).trades.iloc[0]
    assert tr.sl == 2620.123


def test_gold_short_pays_the_spread_at_entry_and_exit():
    # short at bid 2625.179; time exit at ask 2630.160 (first tick after 21:45 deadline)
    sig = Signal("XAUUSDm", -1, T("2025-01-15 10:00"), 2640.0)
    tr = run_gold(QUOTES, [sig]).trades.iloc[0]
    assert (tr.entry, tr.reason, tr.exit) == (2625.179, "time", 2630.160)
    # risk 14.821/oz -> 50/1482.1 = 0.0337 -> 0.03 lots
    assert tr.volume == 0.03
    assert tr.pnl == pytest.approx((2625.179 - 2630.160) * 0.03 * 100)


def test_gold_round_trip_costs_exactly_the_spread():
    # long and immediately flat at the deadline with unchanged prices: loss = spread x 100 x lots
    rows = [("2025-01-15 10:00", 2625.179, 2625.339), ("2025-01-15 21:50", 2625.179, 2625.339)]
    tr = run_gold(rows, [Signal("XAUUSDm", 1, T("2025-01-15 10:00"), 2620.0)]).trades.iloc[0]
    assert tr.pnl == pytest.approx(-0.160 * 100 * tr.volume)


def test_gold_spread_stress_widens_cost_by_half():
    rows = [("2025-01-15 10:00", 2625.179, 2625.339), ("2025-01-15 21:50", 2625.179, 2625.339)]
    tr = run_gold(rows, [Signal("XAUUSDm", 1, T("2025-01-15 10:00"), 2620.0)], spread_mult=1.5).trades.iloc[0]
    assert tr.entry == pytest.approx(2625.379)                     # mid 2625.259 + 0.120
    assert tr.pnl == pytest.approx(-0.240 * 100 * tr.volume)


def test_gold_summer_deadline_follows_new_york_dst():
    # July: rollover 21:00 UTC -> flat by 20:45; a 20:50 tick is the exit
    assert flat_deadline_utc(date(2025, 7, 15)) == T("2025-07-15 20:45")
    rows = [("2025-07-15 10:00", 3340.100, 3340.260), ("2025-07-15 20:44", 3341.000, 3341.160),
            ("2025-07-15 20:50", 3342.000, 3342.160)]
    tr = run_gold(rows, [Signal("XAUUSDm", 1, T("2025-07-15 10:00"), 3330.0)]).trades.iloc[0]
    assert (tr.reason, tr.exit_time, tr.exit) == ("time", T("2025-07-15 20:50"), 3342.0)


# ---------------------------------------------------------------- real Exness gold data

REAL_MONTHS = ["2021-01", "2021-02", "2021-03", "2021-04", "2021-05", "2021-06"]


def _have(months):
    return all(parquet_path(DEFAULT_CACHE, "XAUUSDm", *map(int, m.split("-"))).exists() for m in months)


needs_data = pytest.mark.skipif(not _have(REAL_MONTHS), reason="XAUUSDm 2021-01..06 ticks not downloaded")


@needs_data
def test_real_gold_ticks_are_sane():
    t = pq.read_table(parquet_path(DEFAULT_CACHE, "XAUUSDm", 2021, 3)).to_pandas()
    assert len(t) > 500_000
    assert str(t["ts"].dt.tz) == "UTC" and t["ts"].is_monotonic_increasing
    spread = t["ask"] - t["bid"]
    assert (spread >= 0).all()
    assert 0.05 < spread.median() < 1.0                            # USD per oz on a Standard account
    assert t["bid"].between(1000, 5000).all()                      # gold traded ~1,680-1,760 in March 2021
    # prices carry at most 3 decimals (the symbol's digits)
    assert np.allclose(np.round(t["bid"].to_numpy()[:10000], 3), t["bid"].to_numpy()[:10000])


@needs_data
def test_real_gold_bars_and_orb_have_no_lookahead():
    from bot.backtest.runner import load_bars
    bars = {"XAUUSDm": load_bars("XAUUSDm", "5min", "2021-01-01", "2021-07-01")}
    b = bars["XAUUSDm"]
    assert (b["close_time"] - b.index == pd.Timedelta("5min")).all()
    assert (b["high"] >= b["low"]).all() and (b["ask_low"] >= b["low"]).all()
    assert not (b.index.day_of_week == 5).any()                    # no Saturday bars
    strat = OpeningRangeBreakout(symbols=["XAUUSDm"], session="new_york")
    cuts = list(b["close_time"].iloc[4000::3000])
    check_no_lookahead(strat, bars, cuts)


@needs_data
def test_real_gold_backtest_obeys_every_rule():
    from bot.backtest.runner import backtest
    strat = OpeningRangeBreakout(symbols=["XAUUSDm"], session="new_york")
    res, summ = backtest(strat, ["XAUUSDm"], "2021-02-01", "2021-07-01")
    t = res.trades
    assert len(t) > 10
    latency = pd.Timedelta(milliseconds=load_settings()["execution"]["latency_ms"])
    assert (t["entry_time"] >= t["signal_time"] + latency).all()   # no fill before the order arrives
    longs, shorts = t[t.side == 1], t[t.side == -1]
    assert (longs.loc[longs.reason == "sl", "exit"] <= longs.loc[longs.reason == "sl", "sl"]).all()
    assert (shorts.loc[shorts.reason == "sl", "exit"] >= shorts.loc[shorts.reason == "sl", "sl"]).all()
    assert (t.loc[t.reason == "tp", "exit"] == t.loc[t.reason == "tp", "tp"]).all()
    # day trading: every position is closed on the trading day it was opened
    assert all(trading_day_of(a) == trading_day_of(b) for a, b in zip(t["entry_time"], t["exit_time"]))
    # volumes are whole lot steps and planned risk never exceeds 0.5 % (+ rounding) of 10k-ish equity
    assert np.allclose(np.round(t["volume"] / 0.01), t["volume"] / 0.01)
    assert (t["risk"] <= 0.005 * t["equity_after"].shift(fill_value=10_000) + 1e-6).all()
    # money adds up
    assert res.final_equity == pytest.approx(10_000 + t["pnl"].sum())
    assert summ["trades"] == len(t)
