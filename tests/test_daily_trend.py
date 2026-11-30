import numpy as np
import pandas as pd
import pytest

from bot.sessions import NEW_YORK, trading_day_of
from bot.strategies.base import check_no_lookahead
from bot.strategies.daily_trend import DailyTrend


def hourly(days=60, drift=1.0, seed=1, start="2025-01-05 23:00", noise=0.5):
    """Gold-like hourly bars: open 18:00-17:00 New York, Sunday evening to Friday."""
    idx = pd.date_range(start, periods=days * 24, freq="1h", tz="UTC")
    ny = idx.tz_convert(NEW_YORK)
    ok = [(t.hour != 17) and not (t.weekday() == 5 or (t.weekday() == 4 and t.hour >= 17) or (t.weekday() == 6 and t.hour < 18)) for t in ny]
    idx = idx[ok]
    rng = np.random.default_rng(seed)
    close = 2000 + np.cumsum(drift / 23 + rng.normal(0, noise, len(idx)))
    b = pd.DataFrame({"open": close, "high": close + 1, "low": close - 1, "close": close}, index=idx)
    b["close_time"] = b.index + pd.Timedelta("1h")
    return {"XAUUSDm": b}


@pytest.mark.parametrize("drift,side", [(3.0, 1), (-3.0, -1)])
def test_trades_with_the_trend_once_a_day_at_19_new_york(drift, side):
    sig = DailyTrend(lookback=20).generate(hourly(drift=drift))
    assert len(sig) > 15 and {s.side for s in sig} == {side}
    assert {s.time.tz_convert(NEW_YORK).hour for s in sig} == {19}
    days = [trading_day_of(s.time) for s in sig]
    assert len(set(days)) == len(days) and all(d.weekday() < 5 for d in days)


def test_no_lookahead():
    bars = hourly(days=80, drift=0.0, noise=2.0)
    cuts = list(bars["XAUUSDm"]["close_time"].iloc[500::37])
    for n in (20, 30):
        check_no_lookahead(DailyTrend(lookback=n), bars, cuts)


def test_stop_is_on_the_losing_side_at_k_times_the_average_daily_range():
    bars = hourly(days=60, drift=3.0)
    b = bars["XAUUSDm"]
    for k in (0.75, 1.5):
        s = DailyTrend(lookback=20, stop_atr=k).generate(bars)[-1]
        day = [trading_day_of(t) for t in b.index]
        g = b.groupby(np.asarray(day))
        r = (g["high"].max() - g["low"].min())
        size = g.size()
        r = r[[(d.weekday() < 5) and size[d] >= 12 and d < trading_day_of(s.time) for d in r.index]]
        close = b.loc[b["close_time"] == s.time, "close"].iloc[0]
        assert s.stop_loss == pytest.approx(close - k * r.iloc[-20:].mean())


def test_direction_uses_only_complete_days_and_the_exact_lookback():
    bars = hourly(days=60, drift=0.0, noise=0.0)
    b = bars["XAUUSDm"]
    days = sorted({trading_day_of(t) for t in b.index if trading_day_of(t).weekday() < 5})
    d = days[30]
    mask = np.asarray([trading_day_of(t) for t in b.index])
    b.loc[mask == days[29 - 20], "close"] = 1990.0                # 20 days before D-1: lower, so the move is up
    b.loc[mask == d, "close"] = 1000.0                            # today must not matter
    s = [x for x in DailyTrend(lookback=20).generate(bars) if trading_day_of(x.time) == d]
    assert [x.side for x in s] == [1]


def test_no_signal_without_enough_history_or_on_a_flat_market():
    assert DailyTrend(lookback=120).generate(hourly(days=60)) == []
    assert DailyTrend(lookback=20).generate(hourly(drift=0.0, noise=0.0)) == []


def test_a_day_with_a_hole_is_not_counted():
    bars = hourly(days=60, drift=3.0)
    b = bars["XAUUSDm"]
    d = trading_day_of(b.index[500])
    day = np.asarray([trading_day_of(t) for t in b.index])
    keep = ~((day == d) & (b.groupby(day).cumcount() >= 5))
    full, cut = DailyTrend(lookback=20).generate(bars), DailyTrend(lookback=20).generate({"XAUUSDm": b[keep]})
    assert cut and {x.time for x in cut} <= {x.time for x in full}


def test_bad_parameters():
    for kw in ({"lookback": 0}, {"stop_atr": 0}):
        with pytest.raises(ValueError):
            DailyTrend(**kw)
