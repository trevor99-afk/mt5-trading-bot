import pandas as pd
import pytest

from bot.strategies.base import check_no_lookahead
from bot.strategies.pivot import DailyPivot, pivot_levels


def T(s):
    return pd.Timestamp(s, tz="UTC")


def make_bars(rows):
    """rows: (open_time, high, low, close), synthetic bid bars."""
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "close_time"])
    opens = [T(t) for t, _, _, _ in rows]
    df = pd.DataFrame({
        "open": [c for _, _, _, c in rows],
        "high": [h for _, h, _, _ in rows],
        "low": [lo for _, _, lo, _ in rows],
        "close": [c for _, _, _, c in rows],
        "close_time": [t + pd.Timedelta(minutes=5) for t in opens],
    }, index=pd.DatetimeIndex(opens, name="open_time"))
    return df


def previous_and_current(prev_rows=None, current_rows=None):
    if prev_rows is None:
        prev_rows = [
            ("2025-01-02 08:00", 110, 100, 103),
            ("2025-01-02 08:05", 109, 101, 105),
        ]
    if current_rows is None:
        current_rows = []
    return make_bars(prev_rows + current_rows)


def test_pivot_formula_on_hand_built_previous_day():
    levels = pivot_levels(110.0, 100.0, 105.0)
    assert levels == pytest.approx({"P": 105.0, "R1": 110.0, "S1": 100.0,
                                    "R2": 115.0, "S2": 95.0})


def test_fade_long_and_short():
    bars = previous_and_current(current_rows=[
        ("2025-01-06 08:00", 101, 99, 101),
        ("2025-01-06 08:10", 111, 108, 109),
    ])
    signals = DailyPivot(symbols=["XAUUSDm"], session="london", mode="fade").generate(
        {"XAUUSDm": bars})
    assert len(signals) == 1
    s = signals[0]
    assert s.side == 1
    assert s.stop_loss == pytest.approx(95)
    assert s.take_profit == pytest.approx(105)
    assert s.stop_loss < 101

    bars = previous_and_current(current_rows=[
        ("2025-01-06 08:00", 111, 108, 109),
    ])
    s = DailyPivot(symbols=["XAUUSDm"], session="london", mode="fade").generate(
        {"XAUUSDm": bars})[0]
    assert s.side == -1
    assert s.stop_loss == pytest.approx(115)
    assert s.take_profit == pytest.approx(105)
    assert s.stop_loss > 109


def test_breakout_long_and_short():
    bars = previous_and_current(current_rows=[
        ("2025-01-06 08:00", 112, 110, 111),
    ])
    s = DailyPivot(symbols=["XAUUSDm"], session="london", mode="breakout").generate(
        {"XAUUSDm": bars})[0]
    assert s.side == 1
    assert s.stop_loss == pytest.approx(105)
    assert s.take_profit == pytest.approx(115)
    assert s.stop_loss < 111

    bars = previous_and_current(current_rows=[
        ("2025-01-06 08:00", 109, 99, 99),
    ])
    s = DailyPivot(symbols=["XAUUSDm"], session="london", mode="breakout").generate(
        {"XAUUSDm": bars})[0]
    assert s.side == -1
    assert s.stop_loss == pytest.approx(105)
    assert s.take_profit == pytest.approx(95)
    assert s.stop_loss > 99


def test_one_signal_per_trading_day_and_session_end():
    bars = previous_and_current(current_rows=[
        ("2025-01-06 08:00", 101, 99, 101),
        ("2025-01-06 08:05", 102, 98, 102),
    ])
    signals = DailyPivot(symbols=["XAUUSDm"], session="london").generate({"XAUUSDm": bars})
    assert len(signals) == 1
    assert signals[0].exit_at == T("2025-01-06 16:30")      # bot.sessions London ends 16:30 (GMT in January)


def test_nothing_outside_session_and_nothing_first_day():
    outside = previous_and_current(current_rows=[
        ("2025-01-06 16:35", 101, 99, 101),               # after the 16:30 London close
    ])
    assert DailyPivot(symbols=["XAUUSDm"], session="london").generate(
        {"XAUUSDm": outside}) == []

    first = make_bars([
        ("2025-01-06 08:00", 101, 99, 101),
    ])
    assert DailyPivot(symbols=["XAUUSDm"], session="london").generate(
        {"XAUUSDm": first}) == []


def test_skip_flat_previous_day():
    bars = previous_and_current(
        prev_rows=[("2025-01-02 08:00", 105, 105, 105)],
        current_rows=[("2025-01-06 08:00", 106, 104, 106)],
    )
    assert DailyPivot(symbols=["XAUUSDm"], session="london").generate(
        {"XAUUSDm": bars}) == []


def test_no_lookahead_at_several_cutoffs():
    bars = previous_and_current(current_rows=[
        ("2025-01-06 08:00", 101, 99, 101),
        ("2025-01-06 08:05", 102, 98, 102),
        ("2025-01-06 08:10", 112, 108, 111),
    ])
    strat = DailyPivot(symbols=["XAUUSDm"], session="london", mode="fade")
    full = strat.generate({"XAUUSDm": bars})
    cuts = [T("2025-01-02 08:10"), T("2025-01-06 08:05"),
            T("2025-01-06 08:15")]
    check_no_lookahead(strat, {"XAUUSDm": bars}, cuts)



def test_fade_needs_the_target_above_entry():
    # Claude review: a bar that dips to S1 (100) but closes above P (105) would put the
    # take-profit below the entry; the engine rejects that, so it is not a trigger.
    bars = previous_and_current(current_rows=[("2025-01-06 08:00", 107, 99, 106)])
    assert DailyPivot(symbols=["XAUUSDm"], session="london", mode="fade").generate({"XAUUSDm": bars}) == []
