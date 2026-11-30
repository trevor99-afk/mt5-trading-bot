"""Chronological rolling walk-forward selection and evaluation."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from bot.config import load_settings
from bot.validation.trial_log import DEFAULT_TRIAL_LOG, log_trial


def _utc(value) -> pd.Timestamp:
    t = pd.Timestamp(value)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


@dataclass(frozen=True)
class Fold:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def make_folds(start, end, train_months: int, test_months: int, step_months: int,
               embargo_days: int, holdout_start) -> list[Fold]:
    """Build non-overlapping test folds, with an embargo immediately before each test."""
    if min(train_months, test_months, step_months) <= 0 or embargo_days < 0:
        raise ValueError("month lengths and step must be positive; embargo_days cannot be negative")
    if step_months < test_months:
        raise ValueError("step_months must be >= test_months to prevent overlapping OOS folds")
    start, end, holdout = _utc(start), _utc(end), _utc(holdout_start)
    cutoff = min(end, holdout)
    test_start = start + pd.DateOffset(months=train_months) + pd.Timedelta(days=embargo_days)
    embargo = pd.Timedelta(days=embargo_days)
    folds = []
    while True:
        test_end = test_start + pd.DateOffset(months=test_months)
        train_end = test_start - embargo
        train_start = train_end - pd.DateOffset(months=train_months)
        if test_end > cutoff:
            break
        if train_start >= start and train_end + embargo <= test_start:
            folds.append(Fold(train_start, train_end, test_start, test_end))
        test_start = test_start + pd.DateOffset(months=step_months)
    if not folds:
        raise ValueError("no walk-forward fold fits before the holdout boundary")
    return folds


@dataclass
class WalkForwardResult:
    per_fold: pd.DataFrame
    oos_trades: pd.DataFrame
    train_scores: pd.DataFrame


def _param_combinations(param_grid: dict) -> list[dict]:
    keys = list(param_grid)
    if not keys:
        return [{}]
    vals = [list(param_grid[k]) for k in keys]
    if any(not v for v in vals):
        raise ValueError("each parameter grid must have at least one value")
    return [dict(zip(keys, combo)) for combo in itertools.product(*vals)]


def _metric(summary: dict, name: str) -> float:
    value = summary.get(name, math.nan)
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _trial(strategy, symbols, start, end, role, summary, settings, log_path):
    log_trial(strategy, symbols, start, end, role, summary, settings_overrides=settings or {}, path=log_path)


def walk_forward(strategy_cls, param_grid: dict, symbols: list[str], folds: list[Fold],
                 objective: str = "profit_factor", min_train_trades: int = 30,
                 backtest_fn=None, log_path: Path | None = None,
                 settings: dict | None = None) -> WalkForwardResult:
    """Choose params on each train window, then run that choice once on its test window."""
    if backtest_fn is None:
        from bot.backtest.runner import backtest as backtest_fn
    log_path = DEFAULT_TRIAL_LOG if log_path is None else Path(log_path)
    settings = load_settings() if settings is None else settings
    combos = _param_combinations(param_grid)
    all_scores, fold_rows, pooled = [], [], []
    for fold_id, fold in enumerate(folds):
        scored = []
        for grid_order, params in enumerate(combos):
            strategy = strategy_cls(**params)
            result, summary = backtest_fn(strategy, symbols, fold.train_start, fold.train_end, settings=settings)
            _trial(strategy, symbols, fold.train_start, fold.train_end, "train", summary, settings, log_path)
            score = _metric(summary, objective)
            trades = int(summary.get("trades", len(result.trades)))
            row = {"fold_id": fold_id, "params": params, "objective_name": objective,
                   "objective": score, "trades": trades, "eligible": trades >= min_train_trades,
                   "grid_order": grid_order, "sharpe_daily_ann": summary.get("sharpe_daily_ann"),
                   "sharpe_r": _metric(summary, "sharpe_r")}
            all_scores.append(row)
            if row["eligible"] and not math.isnan(score):
                scored.append(row)
        if not scored:
            fold_rows.append({"fold_id": fold_id, "train_start": fold.train_start, "train_end": fold.train_end,
                              "test_start": fold.test_start, "test_end": fold.test_end,
                              "chosen_params": None, "train_objective": math.nan, "test_trades": 0,
                              "test_profit_factor": math.nan, "test_return_pct": math.nan,
                              "test_max_dd_mtm_pct": math.nan, "test_avg_r": math.nan})
            continue
        best = max(scored, key=lambda r: (r["objective"], -r["grid_order"]))
        chosen = dict(best["params"])
        strategy = strategy_cls(**chosen)
        result, summary = backtest_fn(strategy, symbols, fold.test_start, fold.test_end, settings=settings)
        _trial(strategy, symbols, fold.test_start, fold.test_end, "test", summary, settings, log_path)
        trades = result.trades.copy()
        if len(trades):
            trades["fold_id"] = fold_id
            trades["params"] = [chosen] * len(trades)
            pooled.append(trades)
        fold_rows.append({"fold_id": fold_id, "train_start": fold.train_start, "train_end": fold.train_end,
                          "test_start": fold.test_start, "test_end": fold.test_end,
                          "chosen_params": chosen, "train_objective": best["objective"],
                          "test_trades": int(summary.get("trades", len(trades))),
                          "test_profit_factor": _metric(summary, "profit_factor"),
                          "test_return_pct": _metric(summary, "return_pct"),
                          "test_max_dd_mtm_pct": _metric(summary, "max_dd_mtm_pct"),
                          "test_avg_r": _metric(summary, "avg_r")})
    return WalkForwardResult(pd.DataFrame(fold_rows),
                             pd.concat(pooled, ignore_index=True) if pooled else pd.DataFrame(),
                             pd.DataFrame(all_scores))
