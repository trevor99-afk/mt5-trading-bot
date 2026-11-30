import importlib.util
from pathlib import Path

import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts" / "study_scalp_list.py"
_spec = importlib.util.spec_from_file_location("study_scalp_list", PATH)
st = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(st)
T0 = 1_709_596_800                                                # Tuesday 2024-03-05 00:00 UTC


def grid(mid, t0=T0, spread=0.2, n=None):
    """One tick in the middle of every second unless n says otherwise."""
    mid = np.asarray(mid, float)
    ts = (t0 + np.arange(len(mid))) * 1000 + 500
    g = st.make_grid(ts, mid - spread / 2, mid + spread / 2)
    if n is not None:
        g["n"] = np.asarray(n, float)
    return g


def all_ok(g):
    return np.ones(len(g["mid"]), bool)


def test_grid_uses_the_last_quote_of_each_second_and_marks_stale():
    ts = np.array([100, 900, 1500, 9000]) + T0 * 1000
    g = st.make_grid(ts, np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.2, 2.2, 3.2, 4.2]))
    assert g["bid"].tolist() == [2, 3, 3, 3, 3, 3, 3, 3, 3, 4]
    assert g["n"].tolist() == [2, 1, 0, 0, 0, 0, 0, 0, 0, 1]
    assert g["stale"].tolist() == [False] * 6 + [True] * 3 + [False]


def test_roll_sum():
    assert np.isnan(st.roll_sum(np.arange(5.0), 3)[:2]).all() and st.roll_sum(np.arange(5.0), 3)[2:].tolist() == [3, 6, 9]


def fade_path(after):
    """Flat noise around 2000, a jump to 2003 at second 400, then `after`."""
    rng = np.random.default_rng(0)
    return np.concatenate([2000 + rng.normal(0, 0.05, 400), [2003.0], after])


def test_fade_sells_the_jump_enters_one_second_later_and_takes_profit_at_the_average():
    g = grid(fade_path(np.concatenate([[2003.0] * 5, np.full(400, 2000.0)])))
    r = st.simulate(g, "vwap_fade_wide", all_ok(g))
    first = r[0]
    avg = g["mid"][101:401].mean()
    assert first[1] == pytest.approx((2003.0 - 0.1) - (avg + 0.1), abs=1e-6)            # sold at the bid, bought back at avg + half
    assert first[3] == 5


def test_fade_stop_is_filled_at_the_crossing_quote():
    g = grid(fade_path(np.concatenate([[2003.0] * 3, np.full(400, 2010.0)])))
    r = st.simulate(g, "vwap_fade", all_ok(g))
    jump = [x for x in r if x[1] < -5][0]
    assert jump[1] == pytest.approx((2003.0 - 0.1) - (2010.0 + 0.1), abs=1e-6)


def test_fade_time_exit_pays_the_spread():
    g = grid(fade_path(np.full(400, 2002.0)))
    r = st.simulate(g, "vwap_fade_wide", all_ok(g))
    assert r[0][3] == 300 and r[0][1] == pytest.approx(2002.0 - 0.1 - (2002.0 + 0.1))


def test_fade_only_in_the_quiet_session_and_wide_needs_three_spreads():
    p = fade_path(np.full(400, 2002.0))
    assert len(st.candidates(grid(p, t0=T0 + 8 * 3600), "vwap_fade", all_ok(grid(p)))[0]) == 0
    g = grid(p, spread=1.2)                                        # 3 x 1.2 > 3.0: not wide enough
    assert 400 not in st.candidates(g, "vwap_fade_wide", all_ok(g))[0] and 400 in st.candidates(g, "vwap_fade", all_ok(g))[0]


def test_tick_scalp_follows_the_burst_with_one_spread_target_and_stop():
    n = np.ones(700)
    n[400:405] = 10
    up = np.concatenate([np.full(401, 2000.0), np.linspace(2000.05, 2060, 299)])
    g = grid(up, n=n)
    r = st.simulate(g, "tick_scalp", all_ok(g))
    assert len(r) and r[0][1] == pytest.approx(0.2)                # target: 1 spread net
    down = np.concatenate([np.full(401, 2000.0), [2000.05, 2000.05], np.full(297, 1999.0)])
    g = grid(down, n=n)
    r = st.simulate(g, "tick_scalp", all_ok(g))
    assert r[0][1] < -0.2


def test_breakout_needs_a_tight_range_volume_and_the_busy_session():
    n = np.ones(400)
    n[200] = 5
    p = np.concatenate([np.full(200, 2000.0), np.linspace(2000.1, 2004, 200)])
    g = grid(p, t0=T0 + 9 * 3600, n=n)
    i, side, _, _ = st.candidates(g, "micro_breakout", all_ok(g))
    assert 200 in i and side[list(i).index(200)] == 1
    assert 200 not in st.candidates(grid(p, t0=T0 + 2 * 3600, n=n), "micro_breakout", all_ok(g))[0]
    assert 200 not in st.candidates(grid(p, t0=T0 + 9 * 3600), "micro_breakout", all_ok(g))[0]
    wide = p.copy()
    wide[195] = 1999.0
    assert 200 not in st.candidates(grid(wide, t0=T0 + 9 * 3600, n=n), "micro_breakout", all_ok(g))[0]


@pytest.mark.parametrize("name", st.VARIANTS)
def test_signals_never_use_the_future(name):
    rng = np.random.default_rng(3)
    t0 = T0 + (0 if "fade" in name else 8 * 3600)
    mid = 2000 + np.cumsum(rng.normal(0, 0.08, 3000))
    n = rng.poisson(1.5, 3000) + 30 * (rng.random(3000) < 0.01)       # with bursts
    full = st.candidates(grid(mid, t0, n=n), name, np.ones(3000, bool))
    assert len(full[0]) > 5
    for cut in (900, 1777, 2500):
        part = st.candidates(grid(mid[:cut], t0, n=n[:cut]), name, np.ones(cut, bool))
        keep = full[0] < cut
        assert part[0].tolist() == full[0][keep].tolist() and part[1].tolist() == full[1][keep].tolist()


def test_spread_filter_uses_only_the_previous_hour():
    m = np.full(3 * 3600, 2000.0)
    g = grid(m)
    g["spread"][7200:] = 0.7
    ok = st.allowed(g)
    assert not ok[:3600].any() and ok[3600:7200].all() and not ok[7200:].any()


@pytest.mark.parametrize("hours,ok", [(20, True), (21, False), (23, False), (23.75, True)])
def test_rollover_hours_are_skipped(hours, ok):
    g = grid(np.full(60, 2000.0), t0=T0 + int(hours * 3600))
    sod_ok = st.allowed({**g, "t": np.concatenate([g["t"]])})
    g2 = grid(np.full(7200, 2000.0), t0=T0 + int(hours * 3600) - 5400)
    assert bool(st.allowed(g2)[5400 + 30]) is ok and sod_ok.shape == (60,)


def test_random_walk_loses_about_the_spread():
    """No edge in random prices: net must be near minus one spread for the symmetric rules, never positive."""
    rng = np.random.default_rng(5)
    mid = 2000 + np.cumsum(rng.normal(0, 0.06, 20000))
    g = grid(mid, t0=T0, n=rng.poisson(1.5, 20000))
    r = st.simulate(g, "vwap_fade_wide", all_ok(g))
    assert len(r) > 20 and r[:, 1].mean() < 0.15


def test_never_reads_the_holdout():
    assert max(st.months()) == (2026, 4)
    with pytest.raises(AssertionError, match="holdout"):
        st.run_month((2026, 5))
