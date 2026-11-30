import pytest

from scripts.walkforward import (
    ORB_GRID,
    PULLBACK_GRID,
    PIVOT_GRID,
    build_parser,
    get_strategy_grid,
    make_strategy_class,
)


def test_argument_defaults_and_strategy_choices():
    parser = build_parser()
    args = parser.parse_args(["--strategy", "orb"])
    assert args.strategy == "orb"
    assert args.symbol == "XAUUSDm"
    assert args.session == "new_york"
    assert args.mode is None
    assert args.train_months == 24
    assert args.test_months == 6


def test_strategy_grid_selection():
    assert get_strategy_grid("orb") is ORB_GRID
    assert get_strategy_grid("pullback") is PULLBACK_GRID
    assert get_strategy_grid("pivot") is PIVOT_GRID
    assert ORB_GRID == {
        "range_minutes": [15, 30, 60],
        "tp_r": [1.0, 1.5, 2.0],
        "stop": ["opposite", "mid"],
    }
    assert PULLBACK_GRID == {
        "fast_ema": [20, 34],
        "htf_ema": [50, 100],
        "tp_r": [1.5, 2.0],
    }
    assert PIVOT_GRID == {}


def test_pivot_requires_mode_and_each_mode_builds_strategy():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--strategy", "pivot"])
    args = parser.parse_args(["--strategy", "pivot", "--mode", "fade"])
    assert args.mode == "fade"
    pivot = make_strategy_class("pivot", "XAUUSDm", "london", "fade")
    assert pivot().p["mode"] == "fade"
    pivot = make_strategy_class("pivot", "EURUSDm", "new_york", "breakout")
    assert pivot().p["mode"] == "breakout"
    with pytest.raises(ValueError, match="requires --mode"):
        make_strategy_class("pivot", "XAUUSDm", "london")


def test_pivot_mode_is_rejected_for_tuned_strategies():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--strategy", "pullback", "--mode", "fade"])
