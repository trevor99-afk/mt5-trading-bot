from datetime import date

import numpy as np
import pandas as pd
import pytest

from bot.data.bars import build_bars
from bot.strategies.base import check_no_lookahead
from bot.strategies.orb import OpeningRangeBreakout


def T(s):
    return pd.Timestamp(s, tz="UTC")


def synthetic_ticks(days: int = 40, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-06 00:00", periods=days * 24 * 60, freq="1min", tz="UTC")
    idx = idx[idx.day_of_week < 5]
    px = 1.10 + np.cumsum(rng.normal(0, 0.0002, len(idx)))
    return pd.DataFrame({"bid": px, "ask": px + 0.0001}, index=idx)


def test_orb_has_no_lookahead_on_random_walk():
    bars = {"EURUSDm": build_bars(synthetic_ticks(), "5min")}
    strat = OpeningRangeBreakout(symbols=["EURUSDm"], session="london", lookback_days=5)
    sigs = strat.generate(bars)
    assert len(sigs) > 5
    cuts = [s.time for s in sigs[::3]] + [s.time - pd.Timedelta(minutes=5) for s in sigs[1::3]]
    check_no_lookahead(strat, bars, cuts)


def test_orb_signal_geometry_and_session_times():
    bars = {"EURUSDm": build_bars(synthetic_ticks(), "5min")}
    strat = OpeningRangeBreakout(symbols=["EURUSDm"], session="london", lookback_days=5, range_minutes=30)
    for s in strat.generate(bars):
        # winter: London open 08:00 UTC; range complete 08:30; entries close by 11:00
        assert s.time.time() >= pd.Timestamp("08:35").time()
        assert s.time <= s.time.normalize() + pd.Timedelta(hours=11)
        assert s.exit_at == s.time.normalize() + pd.Timedelta(hours=16)
        day = bars["EURUSDm"].loc[(bars["EURUSDm"].index >= s.time.normalize() + pd.Timedelta(hours=8))
                                  & (bars["EURUSDm"].index < s.time.normalize() + pd.Timedelta(hours=8, minutes=30))]
        hi, lo = day["high"].max(), day["low"].min()
        assert s.stop_loss == pytest.approx(lo if s.side == 1 else hi)
        assert s.tp_r == 1.5


def test_orb_rejects_bad_params():
    with pytest.raises(ValueError):
        OpeningRangeBreakout(session="tokyo")
    with pytest.raises(ValueError):
        OpeningRangeBreakout(stop="wide")


def test_orb_skips_a_range_with_a_missing_middle_bar():
    ticks = synthetic_ticks()
    bars = build_bars(ticks, "5min")
    strat = OpeningRangeBreakout(symbols=["EURUSDm"], session="london", lookback_days=5)
    sigs = strat.generate({"EURUSDm": bars})
    day = sigs[-1].time.normalize()
    hole = bars.index == day + pd.Timedelta(hours=8, minutes=10)    # 08:10 bar of the 08:00-08:30 range
    assert hole.any()
    sigs2 = strat.generate({"EURUSDm": bars[~hole]})
    assert all(s.time.normalize() != day for s in sigs2)
