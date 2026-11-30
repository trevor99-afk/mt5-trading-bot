from dataclasses import dataclass
from math import erf, sqrt
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from bot.validation.gate import evaluate_gate
from bot.validation.stats import (
    block_bootstrap, deflated_sharpe_ratio, param_neighbourhood_ok, probabilistic_sharpe_ratio,
)
from bot.validation.trial_log import count_trials, load_trials, log_trial
from bot.validation.walkforward import Fold, make_folds, walk_forward


class ToyStrategy:
    name = "toy"

    def __init__(self, level=1):
        self.level = level

    def describe(self):
        return {"name": self.name, "level": self.level}


def _ts(value):
    return pd.Timestamp(value, tz="UTC")


def test_folds_respect_embargo_and_holdout_boundary():
    folds = make_folds("2020-01-01", "2022-01-01", 6, 3, 3, 10, "2021-10-01")
    assert folds
    for f in folds:
        assert f.train_end + pd.Timedelta(days=10) <= f.test_start
        assert f.test_end <= pd.Timestamp("2021-10-01", tz="UTC")
        assert f.train_start < f.train_end < f.test_start < f.test_end
    with pytest.raises(ValueError, match="no walk-forward fold"):
        make_folds("2020-01-01", "2020-05-01", 6, 3, 3, 0, "2021-01-01")


def test_walk_forward_selects_on_train_and_runs_only_selection_on_test(tmp_path):
    calls = []

    def fake_backtest(strategy, symbols, start, end, settings=None):
        role = "test" if pd.Timestamp(start) >= pd.Timestamp("2020-07-01", tz="UTC") else "train"
        calls.append((strategy.level, role, start, end))
        n = 4 if role == "train" else 2
        pf = 1.5 if strategy.level == 1 else 2.0
        pnl = [10.0, 20.0] if role == "test" else [1.0] * n
        trades = pd.DataFrame({"pnl": pnl, "r": [0.2] * len(pnl),
                               "exit_time": [_ts("2020-08-01")] * len(pnl),
                               "equity_after": [10000 + sum(pnl[:i + 1]) for i in range(len(pnl))]})
        summary = {"trades": n, "profit_factor": pf, "return_pct": 0.3,
                   "max_dd_mtm_pct": 1.0, "avg_r": 0.2, "sharpe_daily_ann": 1.2}
        return SimpleNamespace(trades=trades), summary

    fold = Fold(_ts("2020-01-01"), _ts("2020-07-01"), _ts("2020-07-01"), _ts("2020-10-01"))
    result = walk_forward(ToyStrategy, {"level": [1, 2]}, ["X"], [fold], min_train_trades=3,
                          backtest_fn=fake_backtest, log_path=tmp_path / "trials.jsonl")
    assert result.per_fold.iloc[0].chosen_params == {"level": 2}
    assert result.per_fold.iloc[0].test_trades == 2
    assert len(result.oos_trades) == 2 and set(result.oos_trades.fold_id) == {0}
    assert len(result.train_scores) == 2
    assert [r[1] for r in calls] == ["train", "train", "test"]
    assert [t["role"] for t in load_trials(tmp_path / "trials.jsonl")] == ["train", "train", "test"]


def test_trial_log_appends_and_enforces_single_holdout(tmp_path):
    p = tmp_path / "trials.jsonl"
    log_trial(ToyStrategy(1), ["X"], "2020-01-01", "2020-02-01", "explore", {"trades": 3}, path=p)
    log_trial(ToyStrategy(1), ["X"], "2020-02-01", "2020-03-01", "holdout", {"trades": 4}, path=p)
    with pytest.raises(ValueError, match="holdout already used"):
        log_trial(ToyStrategy(1), ["X"], "2020-03-01", "2020-04-01", "holdout", {}, path=p)
    log_trial(ToyStrategy(1), ["X"], "2020-03-01", "2020-04-01", "holdout", {}, path=p, force=True)
    assert count_trials("toy", p) == 3
    assert len(load_trials(p)) == 3
    assert len(load_trials(p)[0]["code_fingerprint"]) == 64


def test_psr_hand_value_and_dsr_multiple_testing_penalty():
    sr, n, skew, kurt = 0.5, 20, 0.0, 3.0
    expected = 0.5 * (1 + erf((sr * sqrt(n - 1) / sqrt(1 + 0.5 ** 2 / 2)) / sqrt(2)))
    assert probabilistic_sharpe_ratio(sr, n, skew=skew, kurtosis=kurt) == pytest.approx(expected)
    one = deflated_sharpe_ratio(0.5, n, 1, trial_sharpe_variance=1)
    many = deflated_sharpe_ratio(0.5, n, 50, trial_sharpe_variance=1)
    assert many < one


def test_bootstrap_is_seeded_and_neighbour_check_uses_adjacent_points():
    x = np.array([0.2, -0.1, 0.3, -0.05, 0.2, 0.1])
    a = block_bootstrap(x, n_boot=100, block_size=2, method="stationary", seed=9)
    b = block_bootstrap(x, n_boot=100, block_size=2, method="stationary", seed=9)
    assert np.array_equal(a.totals, b.totals)
    assert a.total_percentiles == b.total_percentiles
    scores = pd.DataFrame([{"params": {"x": 1}, "objective": 1.5},
                           {"params": {"x": 2}, "objective": 1.2}])
    assert param_neighbourhood_ok(scores, {"x": 1}, 1.0)
    assert not param_neighbourhood_ok(scores, {"x": 1}, 1.3)


def _gate_fixture(bad=False):
    n = 300
    r = np.tile([0.2, 0.25, 0.15], 100)
    pnl = np.tile([20.0, 25.0, 15.0], 100)
    if bad:
        pnl = -np.abs(pnl)
        r = -np.abs(r)
    trades = pd.DataFrame({"pnl": pnl, "r": r, "fold_id": np.repeat([0, 1], n // 2)})
    folds = pd.DataFrame({"fold_id": [0, 1], "chosen_params": [{"x": 1}, {"x": 1}],
                          "test_trades": [150, 150], "test_return_pct": [-20 if bad else 4, 5],
                          "test_max_dd_mtm_pct": [20 if bad else 5, 6]})
    scores = pd.DataFrame([{"params": {"x": 1}, "objective": 2.0},
                           {"params": {"x": 2}, "objective": 1.5}])
    wf = SimpleNamespace(per_fold=folds, oos_trades=trades, train_scores=scores)
    stress = {"return_pct": 3 if not bad else -2}
    stress_cfg = {"execution": {"spread_mult": 1.5, "latency_ms": 500}}
    base_cfg = {"execution": {"latency_ms": 250}}
    return wf, stress, stress_cfg, base_cfg


def test_gate_passes_good_and_reports_failures_for_bad():
    wf, stress, stress_cfg, base_cfg = _gate_fixture()
    good = evaluate_gate(wf, stress, stress_settings=stress_cfg, base_settings=base_cfg,
                         chosen_params={"x": 1}, neighbourhood_threshold=1.0,
                         bootstrap_samples=200, bootstrap_seed=4, trial_sharpe_variance=0.01)
    assert good.passed, good.text
    wf, stress, stress_cfg, base_cfg = _gate_fixture(bad=True)
    bad = evaluate_gate(wf, stress, stress_settings=stress_cfg, base_settings=base_cfg,
                        chosen_params={"x": 1}, neighbourhood_threshold=1.0,
                        bootstrap_samples=200, bootstrap_seed=4, trial_sharpe_variance=0.01)
    assert not bad.passed
    assert not bad.criteria["oos_profit_factor"].passed
    assert not bad.criteria["fold_return_floor"].passed
    assert not bad.criteria["max_drawdown"].passed
    assert not bad.criteria["stress_profitable"].passed
    assert not bad.criteria["bootstrap_5pct_total_r"].passed


# ---------------------------------------------------------------- Claude review fixes (2026-11-24)

def test_dsr_needs_trial_information():
    with pytest.raises(ValueError, match="trial_sharpes or trial_sharpe_variance"):
        deflated_sharpe_ratio(0.2, 300, 10)


def test_gate_uses_trial_sharpes_from_train_scores_and_checks_neighbours_per_fold():
    wf, stress, stress_cfg, base_cfg = _gate_fixture()
    # fold 0 chose x=1, fold 1 chose x=2; each fold's neighbours are judged on that fold's grid
    wf.per_fold["chosen_params"] = [{"x": 1}, {"x": 2}]
    wf.train_scores = pd.DataFrame([
        {"fold_id": 0, "params": {"x": 1}, "objective": 2.0, "sharpe_r": 0.10},
        {"fold_id": 0, "params": {"x": 2}, "objective": 1.5, "sharpe_r": 0.05},
        {"fold_id": 1, "params": {"x": 1}, "objective": 1.4, "sharpe_r": 0.04},
        {"fold_id": 1, "params": {"x": 2}, "objective": 1.8, "sharpe_r": 0.08},
    ])
    rep = evaluate_gate(wf, stress, stress_settings=stress_cfg, base_settings=base_cfg,
                        bootstrap_samples=200, bootstrap_seed=4)
    assert rep.criteria["parameter_neighbours"].passed
    assert np.isfinite(rep.criteria["deflated_sharpe"].value)    # derived from sharpe_r, not a guess
    # without any trial Sharpe information the DSR check fails closed
    wf.train_scores = wf.train_scores.drop(columns="sharpe_r")
    rep2 = evaluate_gate(wf, stress, stress_settings=stress_cfg, base_settings=base_cfg,
                         bootstrap_samples=200, bootstrap_seed=4)
    assert not rep2.criteria["deflated_sharpe"].passed


def test_explicit_chosen_params_are_checked_in_every_fold():
    wf, stress, stress_cfg, base_cfg = _gate_fixture()
    wf.train_scores = pd.DataFrame([
        {"fold_id": 0, "params": {"x": 1}, "objective": 2.0, "sharpe_r": 0.10},
        {"fold_id": 0, "params": {"x": 2}, "objective": 1.5, "sharpe_r": 0.05},
        {"fold_id": 1, "params": {"x": 1}, "objective": 1.6, "sharpe_r": 0.06},
        {"fold_id": 1, "params": {"x": 2}, "objective": 0.7, "sharpe_r": -0.02},   # bad neighbour in fold 1
    ])
    rep = evaluate_gate(wf, stress, stress_settings=stress_cfg, base_settings=base_cfg,
                        chosen_params={"x": 1}, bootstrap_samples=200, bootstrap_seed=4)
    assert not rep.criteria["parameter_neighbours"].passed


def test_gate_reports_one_point_grid_neighbour_check_not_applicable():
    wf, stress, stress_cfg, base_cfg = _gate_fixture()
    wf.train_scores = pd.DataFrame([
        {"fold_id": 0, "params": {}, "objective": 2.0, "sharpe_r": 0.10},
        {"fold_id": 1, "params": {}, "objective": 1.8, "sharpe_r": 0.08},
    ])
    wf.per_fold["chosen_params"] = [{}, {}]
    rep = evaluate_gate(wf, stress, stress_settings=stress_cfg, base_settings=base_cfg,
                        bootstrap_samples=200, bootstrap_seed=4)
    criterion = rep.criteria["parameter_neighbours"]
    assert not criterion.passed
    assert "not applicable" in str(criterion.value)
    assert "one-point grid" in str(criterion.value)
