"""Demo-readiness gate for pooled walk-forward results."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from bot.validation.stats import block_bootstrap, deflated_sharpe_ratio, param_neighbourhood_ok


@dataclass
class Criterion:
    passed: bool
    value: object
    threshold: object


@dataclass
class GateReport:
    criteria: dict[str, Criterion]
    passed: bool
    text: str


def evaluate_gate(walk_forward_result, stress_summary: dict | None = None, *,
                  stress_settings: dict | None = None, base_settings: dict | None = None,
                  chosen_params: dict | None = None, min_profit_factor: float = 1.3,
                  min_oos_trades: int = 300, min_trades_per_fold: int = 50,
                  min_fold_return_pct: float = -10.0, max_drawdown_pct: float = 15.0,
                  required_spread_mult: float = 1.5, extra_latency_ms: int = 250,
                  neighbourhood_threshold: float = 1.0, bootstrap_samples: int = 2000,
                  bootstrap_block_size: int = 10, bootstrap_seed: int = 0,
                  min_bootstrap_total_r: float = 0.0, min_dsr: float = 0.95,
                  n_trials: int | None = None, trial_sharpes=None,
                  trial_sharpe_variance: float | None = None, initial_equity: float = 10_000.0) -> GateReport:
    """Evaluate PLAN.md's demo gate. Stress settings must attest the run configuration."""
    folds = walk_forward_result.per_fold
    trades = walk_forward_result.oos_trades
    pnl = trades["pnl"].to_numpy(float) if len(trades) and "pnl" in trades else np.array([], dtype=float)
    wins, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    pf = wins / losses if losses > 0 else (math.inf if wins > 0 else 0.0)
    total_trades = len(trades)
    fold_counts = folds.get("test_trades", []).tolist() if len(folds) else []
    per_fold_ok = bool(fold_counts) and all(int(n) >= min_trades_per_fold for n in fold_counts)
    fold_returns = folds.get("test_return_pct", []).to_numpy(float) if len(folds) else np.array([])
    fold_return_min = float(np.nanmin(fold_returns)) if len(fold_returns) and np.isfinite(fold_returns).any() else math.nan
    fold_return_ok = bool(len(fold_returns)) and np.isfinite(fold_returns).all() and fold_return_min >= min_fold_return_pct
    fold_dd = folds.get("test_max_dd_mtm_pct", []).to_numpy(float) if len(folds) else np.array([])
    max_dd = float(np.nanmax(fold_dd)) if len(fold_dd) and np.isfinite(fold_dd).any() else math.nan
    dd_ok = math.isfinite(max_dd) and max_dd <= max_drawdown_pct

    stress_return = float(stress_summary.get("return_pct", math.nan)) if stress_summary else math.nan
    stress_exec = (stress_settings or {}).get("execution", stress_settings or {})
    base_exec = (base_settings or {}).get("execution", base_settings or {})
    spread_used = stress_exec.get("spread_mult")
    latency_used = stress_exec.get("latency_ms")
    base_latency = base_exec.get("latency_ms")
    stress_config_ok = (spread_used is not None and float(spread_used) >= required_spread_mult
                        and latency_used is not None and base_latency is not None
                        and int(latency_used) >= int(base_latency) + extra_latency_ms)
    stress_ok = math.isfinite(stress_return) and stress_return > 0 and stress_config_ok

    scores = walk_forward_result.train_scores
    # Neighbours are always judged per fold, on that fold's own training grid: by default
    # each fold's own choice; with chosen_params (a frozen candidate), that one parameter set
    # must have good neighbours in EVERY fold (deliberate; Codex review 2026-11-24 noted it).
    checks = []
    neighbour_applicable = True
    for _, f in (folds.iterrows() if len(folds) else []):
        fold_scores = scores[scores["fold_id"] == f["fold_id"]] if "fold_id" in scores else scores
        params = chosen_params if chosen_params is not None else f.get("chosen_params")
        if isinstance(params, dict):
            observed = []
            if "params" in fold_scores:
                for value in fold_scores["params"]:
                    if isinstance(value, dict):
                        key = repr(sorted(value.items()))
                        if key not in observed:
                            observed.append(key)
            if len(observed) <= 1:
                neighbour_applicable = False
            else:
                checks.append(param_neighbourhood_ok(fold_scores, params, neighbourhood_threshold))
    neighbour_ok = neighbour_applicable and bool(checks) and all(checks)
    neighbour_value = neighbour_ok if neighbour_applicable else (
        "not applicable (one-point grid, or a fold scored < 2 parameter sets): fails closed")
    neighbour_threshold = (f"all observed adjacent grid scores >= {neighbourhood_threshold}"
                           if neighbour_applicable else "not applicable: no neighbouring parameters")

    rs = trades["r"].to_numpy(float) if len(trades) and "r" in trades else np.array([], dtype=float)
    if len(rs) and np.isfinite(rs).all():
        boot = block_bootstrap(rs, n_boot=bootstrap_samples, block_size=bootstrap_block_size,
                               seed=bootstrap_seed, method="stationary")
        boot5 = boot.total_percentiles[5]
    else:
        boot5 = math.nan
    bootstrap_ok = math.isfinite(boot5) and boot5 > min_bootstrap_total_r

    # DSR is calculated over trade-level R observations; trial Sharpes should use the same unit.
    if len(rs) >= 2 and np.isfinite(rs).all() and float(np.std(rs, ddof=1)) > 0:
        sharpe = float(np.mean(rs) / np.std(rs, ddof=1))
        centered = rs - np.mean(rs)
        skew = float(np.mean(centered ** 3) / np.std(rs, ddof=0) ** 3)
        kurtosis = float(np.mean(centered ** 4) / np.std(rs, ddof=0) ** 4)
        if trial_sharpes is None and trial_sharpe_variance is None and "sharpe_r" in scores:
            vals = scores["sharpe_r"].to_numpy(float)
            trial_sharpes = vals[np.isfinite(vals)] if np.isfinite(vals).sum() > 1 else None
        if n_trials is None:   # distinct configurations tried (pass the trial-log count to include exploration)
            n_trials = max(1, len({repr(sorted(p.items())) for p in scores.get("params", []) if isinstance(p, dict)}))
        if trial_sharpes is None and trial_sharpe_variance is None:
            dsr = math.nan     # cannot deflate without the trials' Sharpe ratios: fail closed
        else:
            dsr = deflated_sharpe_ratio(sharpe, len(rs), n_trials, trial_sharpes,
                                        trial_sharpe_variance, skew, kurtosis)
    else:
        dsr = math.nan

    criteria = {
        "oos_profit_factor": Criterion(pf >= min_profit_factor, pf, f">= {min_profit_factor}"),
        "oos_trade_count": Criterion(total_trades >= min_oos_trades, total_trades, f">= {min_oos_trades}"),
        "trades_per_fold": Criterion(per_fold_ok, fold_counts, f">= {min_trades_per_fold} each"),
        "fold_return_floor": Criterion(fold_return_ok, fold_return_min, f">= {min_fold_return_pct}% each"),
        "max_drawdown": Criterion(dd_ok, max_dd, f"<= {max_drawdown_pct}%"),
        "stress_profitable": Criterion(stress_ok, {"return_pct": stress_return,
            "spread_mult": spread_used, "latency_ms": latency_used},
            f"return > 0 with spread_mult >= {required_spread_mult} and latency +{extra_latency_ms}ms"),
        "parameter_neighbours": Criterion(neighbour_ok, neighbour_value,
            neighbour_threshold),
        "bootstrap_5pct_total_r": Criterion(bootstrap_ok, boot5, f"> {min_bootstrap_total_r}"),
        "deflated_sharpe": Criterion(math.isfinite(dsr) and dsr >= min_dsr, dsr, f">= {min_dsr}"),
    }
    passed = all(c.passed for c in criteria.values())
    lines = [f"Demo validation gate: {'PASS' if passed else 'FAIL'}"]
    lines.extend(f"- {name}: {'PASS' if c.passed else 'FAIL'} (value={c.value}; threshold={c.threshold})"
                 for name, c in criteria.items())
    return GateReport(criteria, passed, "\n".join(lines))
