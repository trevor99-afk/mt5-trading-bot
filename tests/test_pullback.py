import numpy as np
import pandas as pd
import pytest

from bot.data.bars import build_bars
from bot.sessions import LONDON_SESSION, NEW_YORK_SESSION, trading_day_of
from bot.strategies.base import check_no_lookahead
from bot.strategies.pullback import TrendPullback

SYM = "EURUSDm"
SLOPE = 1e-5          # trend: 1 pip per 10 minutes


def T(s):
    t = pd.Timestamp(s)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def path_ticks(slope, moves=(), days=5, base=1.10, spread=0.0001, start="2025-01-06 00:00"):
    """1-minute ticks on a straight trend (`slope` per minute) plus extra moves.

    Each move (start, minutes, delta) shifts the price linearly by `delta` over `minutes` and
    keeps it there. Starts Monday 2025-01-06 (winter: London = UTC, New York = UTC-5), so the
    1h EMA(50) + 5-bar slope is warm from Wednesday morning; scenarios use Thursday/Friday."""
    idx = pd.date_range(start, periods=days * 24 * 60, freq="1min", tz="UTC")
    idx = idx[idx.day_of_week < 5]
    px = base + slope * np.asarray((idx - idx[0]) / pd.Timedelta(minutes=1))
    for at, n, delta in moves:
        x = np.asarray((idx - T(at)) / pd.Timedelta(minutes=1))
        px = px + delta * np.clip(x / n, 0, 1)
    return pd.DataFrame({"bid": px, "ask": px + spread}, index=idx)


def dip(at, depth, minutes=15):
    """A pullback: move by `depth` over `minutes`, then back to the trend line."""
    return [(at, minutes, depth), (T(at) + pd.Timedelta(minutes=minutes), minutes, -depth)]


def bars_of(ticks):
    return build_bars(ticks, "5min")


def random_walk_bars(days=40, seed=3, start="2025-01-06 00:00"):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=days * 24 * 60, freq="1min", tz="UTC")
    idx = idx[idx.day_of_week < 5]
    px = 1.10 + np.cumsum(rng.normal(0, 0.0002, len(idx)))
    return build_bars(pd.DataFrame({"bid": px, "ask": px + 0.0001}, index=idx), "5min")


def in_window(f, start, end):
    return f.loc[(f.index >= T(start)) & (f.index < T(end))]


def test_long_signal_on_an_uptrend_pullback():
    b = bars_of(path_ticks(SLOPE, dip("2025-01-09 09:00", -0.0015)))
    strat = TrendPullback(symbols=[SYM])
    sigs = strat.generate({SYM: b})
    assert len(sigs) == 1
    s = sigs[0]
    # bars 09:00..09:15 close under the M5 EMA(20); the 09:20 bar (closing 09:25) closes back above
    assert (s.side, s.time) == (1, T("2025-01-09 09:25"))
    f = strat.features(b)
    k = b.index.get_loc(T("2025-01-09 09:20"))
    assert b["close"].iat[k] > f["ema_fast"].iat[k] and b["close"].iat[k - 1] <= f["ema_fast"].iat[k - 1]
    assert f["trend"].iat[k] == 1
    dip_low = b.loc[T("2025-01-09 09:00"):T("2025-01-09 09:20"), "low"].min()
    assert 0 < s.stop_loss < dip_low < b["close"].iat[k]
    assert s.tp_r == 2.0 and s.take_profit is None
    assert s.exit_at == T("2025-01-09 16:30")          # London 16:30, winter = UTC
    assert s.tag == "pullback_london"


def test_short_signal_mirrors_the_long():
    b = bars_of(path_ticks(-SLOPE, dip("2025-01-09 09:00", +0.0015)))
    sigs = TrendPullback(symbols=[SYM]).generate({SYM: b})
    assert len(sigs) == 1
    s = sigs[0]
    assert (s.side, s.time) == (-1, T("2025-01-09 09:25"))
    k = b.index.get_loc(T("2025-01-09 09:20"))
    dip_high_ask = b.loc[T("2025-01-09 09:00"):T("2025-01-09 09:20"), "ask_high"].max()
    assert s.stop_loss > dip_high_ask > b["ask_close"].iat[k]       # short stops trigger on the ask
    assert s.tp_r == 2.0 and s.exit_at == T("2025-01-09 16:30")


@pytest.mark.parametrize("slope,rally,pullback,blocked", [
    (-SLOPE, +0.0040, -0.0015, "long_trigger"),    # M5 long setup inside a 1h downtrend
    (+SLOPE, -0.0040, +0.0015, "short_trigger"),   # M5 short setup inside a 1h uptrend
])
def test_no_signal_against_the_higher_timeframe_trend(slope, rally, pullback, blocked):
    moves = [("2025-01-09 08:00", 120, rally)] + dip("2025-01-09 09:30", pullback)
    b = bars_of(path_ticks(slope, moves))
    strat = TrendPullback(symbols=[SYM])
    f = in_window(strat.features(b), "2025-01-09 08:00", "2025-01-09 14:00")
    setup = f[f[blocked]]
    assert len(setup) >= 1                                  # the M5 pattern is there ...
    assert (setup["trend"] == np.sign(slope)).all()         # ... but against the 1h trend
    assert (setup["side"] == 0).all()
    want_side = 1 if blocked == "long_trigger" else -1
    assert not [s for s in strat.generate({SYM: b}) if s.side == want_side]


def test_stop_is_swing_extreme_plus_atr_buffer_on_the_correct_side():
    b = random_walk_bars()
    for session in ("london", "new_york"):
        strat = TrendPullback(symbols=[SYM], session=session)
        sigs = strat.generate({SYM: b})
        assert len(sigs) > 10 and {s.side for s in sigs} == {1, -1}
        prev_close = b["close"].shift(1)
        tr = np.maximum(b["high"] - b["low"],
                        np.maximum((b["high"] - prev_close).abs(), (b["low"] - prev_close).abs()))
        tr.iloc[0] = b["high"].iloc[0] - b["low"].iloc[0]
        for s in sigs:
            k = int(np.flatnonzero(b["close_time"] == s.time)[0])
            atr = tr.iloc[k - 13:k + 1].mean()
            assert s.stop_loss > 0
            if s.side == 1:
                assert s.stop_loss == pytest.approx(b["low"].iloc[k - 9:k + 1].min() - 0.25 * atr, abs=1e-12)
                assert s.stop_loss < b["close"].iloc[k]
            else:
                assert s.stop_loss == pytest.approx(b["ask_high"].iloc[k - 9:k + 1].max() + 0.25 * atr, abs=1e-12)
                assert s.stop_loss > b["ask_close"].iloc[k]


def test_at_most_one_signal_per_symbol_per_session_day():
    moves = (dip("2025-01-09 09:00", -0.0015) + dip("2025-01-09 12:00", -0.0015)
             + dip("2025-01-10 09:00", -0.0015))
    b = bars_of(path_ticks(SLOPE, moves))
    strat = TrendPullback(symbols=[SYM])
    f = strat.features(b)
    in_session = f[(f["side"] != 0) & (f.index.hour >= 8) & (f.index.hour < 14)]
    assert len(in_session) == 3                             # three valid setups ...
    sigs = strat.generate({SYM: b})
    assert [(s.time, s.side) for s in sigs] == [(T("2025-01-09 09:25"), 1), (T("2025-01-10 09:25"), 1)]


def test_signals_only_inside_the_session_entry_window():
    # 03:00 before London, 15:00 inside London but after the last entry (08:00 + 360 min = 14:00),
    # 18:00 after London closes (16:30). New York (13:00-21:00 UTC in winter) takes the 15:00 one.
    moves = dip("2025-01-09 03:00", -0.0015) + dip("2025-01-09 15:00", -0.0015) + dip("2025-01-09 18:00", -0.0015)
    b = bars_of(path_ticks(SLOPE, moves))
    f = TrendPullback(symbols=[SYM]).features(b)
    assert (in_window(f, "2025-01-09 00:00", "2025-01-09 21:00")["side"] != 0).sum() == 3
    assert TrendPullback(symbols=[SYM], session="london").generate({SYM: b}) == []
    ny = TrendPullback(symbols=[SYM], session="new_york").generate({SYM: b})
    assert [(s.time, s.side, s.exit_at, s.tag) for s in ny] == [
        (T("2025-01-09 15:25"), 1, T("2025-01-09 21:00"), "pullback_new_york")]


@pytest.mark.parametrize("session,window", [("london", LONDON_SESSION), ("new_york", NEW_YORK_SESSION)])
def test_session_windows_are_dst_safe_and_capped(session, window):
    b = random_walk_bars(days=45, seed=11, start="2025-03-03 00:00")   # spans US and UK DST changes
    sigs = TrendPullback(symbols=[SYM], session=session).generate({SYM: b})
    assert len(sigs) > 10
    days = [trading_day_of(s.time) for s in sigs]
    assert len(days) == len(set(days))
    assert sigs == sorted(sigs, key=lambda s: s.time)
    for s, day in zip(sigs, days):
        start, end = window.window_utc(day)
        assert start + pd.Timedelta(minutes=5) <= s.time <= start + pd.Timedelta(minutes=360)
        assert s.exit_at == end


def test_pullback_has_no_lookahead_on_random_walk():
    bars = {SYM: random_walk_bars()}
    for session in ("london", "new_york"):
        strat = TrendPullback(symbols=[SYM], session=session)
        sigs = strat.generate(bars)
        assert len(sigs) > 10
        ct = bars[SYM]["close_time"]
        cuts = ([s.time for s in sigs[::3]] + [s.time - pd.Timedelta(minutes=5) for s in sigs[1::3]]
                + list(ct.iloc[700::1777]))                 # arbitrary, mostly mid-hour cuts
        check_no_lookahead(strat, bars, cuts)


def test_features_use_only_closed_bars_including_the_1h_trend():
    # Rewriting every bar after a cut must not change any feature at or before it. This also
    # catches reading the still-forming 1h bar, which check_no_lookahead (truncation) only
    # notices when the trend happens to flip on a signal bar.
    b = random_walk_bars(days=12)
    strat = TrendPullback(symbols=[SYM])
    full = strat.features(b)
    price_cols = ["open", "high", "low", "close", "ask_open", "ask_high", "ask_low", "ask_close"]
    cuts = list(b["close_time"].iloc[800::41]) + [T("2025-01-15 13:00")]   # mid-hour and on the hour
    for cut in cuts:
        future = b["close_time"] > cut
        bent = b.copy()
        bent.loc[future, price_cols] = bent.loc[future, price_cols] * 1.05 + 0.01   # rewrite the future
        past = (b["close_time"] <= cut).to_numpy()
        pd.testing.assert_frame_equal(strat.features(bent)[past], full[past])


def test_no_signal_across_a_data_hole():
    b = bars_of(path_ticks(SLOPE, dip("2025-01-09 09:00", -0.0015)))
    strat = TrendPullback(symbols=[SYM])
    assert len(strat.generate({SYM: b})) == 1
    # the last bar under the EMA is missing: the 09:20 close is not compared with a stale bar
    hole = b.index == T("2025-01-09 09:15")
    assert strat.generate({SYM: b[~hole]}) == []
    # the 08:00-09:00 hour has no data: the trend for the 09:xx bars is unknown -> no trade
    hour = (b.index >= T("2025-01-09 08:00")) & (b.index < T("2025-01-09 09:00"))
    assert strat.generate({SYM: b[~hour]}) == []


def test_rejects_bad_params():
    for bad in [dict(session="tokyo"), dict(htf="7min"), dict(htf="5min"), dict(htf="7h"),
                dict(fast_ema=0), dict(max_pullback_bars=1.5), dict(tp_r=0), dict(atr_buffer=-0.1)]:
        with pytest.raises(ValueError):
            TrendPullback(**bad)


def test_describe_lists_the_strategy_and_its_defaults():
    d = TrendPullback().describe()
    assert d["name"] == "pullback" and d["timeframe"] == "5min"
    assert {k: d[k] for k in ("session", "htf", "htf_ema", "htf_slope_bars", "fast_ema", "max_pullback_bars",
                              "swing_bars", "atr_bars", "atr_buffer", "tp_r", "last_entry_minutes")} == {
        "session": "london", "htf": "1h", "htf_ema": 50, "htf_slope_bars": 5, "fast_ema": 20,
        "max_pullback_bars": 12, "swing_bars": 10, "atr_bars": 14, "atr_buffer": 0.25, "tp_r": 2.0,
        "last_entry_minutes": 360}
