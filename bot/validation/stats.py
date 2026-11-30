"""Selection-bias statistics and block-bootstrap helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import pandas as pd

_NORMAL = NormalDist()


def probabilistic_sharpe_ratio(sharpe: float, n_obs: int, benchmark: float = 0.0,
                               skew: float = 0.0, kurtosis: float = 3.0) -> float:
    """PSR with Pearson kurtosis; Sharpe and benchmark must use the same period units."""
    if n_obs < 2 or kurtosis < 1 or not np.isfinite([sharpe, benchmark, skew, kurtosis]).all():
        return math.nan
    denom2 = 1.0 - skew * sharpe + ((kurtosis - 1.0) / 4.0) * sharpe * sharpe
    if denom2 <= 0:
        return math.nan
    z = (sharpe - benchmark) * math.sqrt(n_obs - 1) / math.sqrt(denom2)
    return float(_NORMAL.cdf(z))


def _expected_max_sharpe(n_trials: int, mean: float, std: float) -> float:
    if n_trials <= 1 or std == 0:
        return mean
    gamma = 0.5772156649015329
    # Expected maximum of N normal trial Sharpes (Euler-Mascheroni approximation).
    a = _NORMAL.inv_cdf(1.0 - 1.0 / n_trials)
    b = _NORMAL.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return float(mean + std * ((1.0 - gamma) * a + gamma * b))


def deflated_sharpe_ratio(sharpe: float, n_obs: int, n_trials: int,
                          trial_sharpes=None, trial_sharpe_variance: float | None = None,
                          skew: float = 0.0, kurtosis: float = 3.0) -> float:
    """PSR against the expected maximum Sharpe across all tried strategies.

    Needs the Sharpe ratios of the trials (same units as `sharpe`) or an explicit
    variance of them: a guessed scale makes the benchmark meaningless (Claude review:
    a default variance of 1.0 in per-trade R units failed every strategy).
    """
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if trial_sharpes is not None:
        values = np.asarray(trial_sharpes, dtype=float)
        values = values[np.isfinite(values)]
        mean = float(values.mean()) if len(values) else 0.0
        variance = float(values.var(ddof=1)) if len(values) > 1 else 0.0
    elif trial_sharpe_variance is not None:
        mean, variance = 0.0, float(trial_sharpe_variance)
    else:
        raise ValueError("deflated_sharpe_ratio needs trial_sharpes or trial_sharpe_variance")
    if variance < 0 or not math.isfinite(variance):
        raise ValueError("trial Sharpe variance must be finite and nonnegative")
    benchmark = _expected_max_sharpe(n_trials, mean, math.sqrt(variance))
    return probabilistic_sharpe_ratio(sharpe, n_obs, benchmark, skew, kurtosis)


@dataclass
class BootstrapResult:
    total_percentiles: dict[int, float]
    profit_factor_percentiles: dict[int, float]
    totals: np.ndarray
    profit_factors: np.ndarray


def block_bootstrap(values, n_boot: int = 2000, block_size: int = 10, method: str = "stationary",
                    seed: int = 0, percentiles=(5, 50, 95)) -> BootstrapResult:
    """Bootstrap dependent return/R observations; stationary or moving blocks, circular."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("values must be a nonempty finite 1-D series")
    if n_boot < 1 or block_size < 1:
        raise ValueError("n_boot and block_size must be positive")
    if method not in {"stationary", "moving"}:
        raise ValueError("method must be 'stationary' or 'moving'")
    rng = np.random.default_rng(seed)
    n = len(x)
    totals = np.empty(n_boot)
    pfs = np.empty(n_boot)
    for b in range(n_boot):
        sample = []
        while len(sample) < n:
            start = int(rng.integers(n))
            if method == "stationary":
                length = int(rng.geometric(1.0 / block_size))
                sample.extend(x[(start + np.arange(length)) % n])
            else:
                length = min(block_size, n - len(sample))
                start = int(rng.integers(max(1, n - length + 1)))
                sample.extend(x[start:start + length])
        r = np.asarray(sample[:n])
        totals[b] = r.sum()
        wins, losses = r[r > 0].sum(), -r[r < 0].sum()
        pfs[b] = wins / losses if losses > 0 else (math.inf if wins > 0 else 0.0)
    # Inverted-CDF quantiles avoid undefined interpolation such as inf - inf when
    # a bootstrap sample contains no losing observations (PF is then +infinity).
    q = {int(p): float(np.percentile(totals, p, method="inverted_cdf")) for p in percentiles}
    qpf = {int(p): float(np.percentile(pfs, p, method="inverted_cdf")) for p in percentiles}
    return BootstrapResult(q, qpf, totals, pfs)


def param_neighbourhood_ok(train_scores, chosen: dict, threshold: float,
                           params_col: str = "params", score_col: str = "objective") -> bool:
    """Require every observed one-coordinate grid neighbour to clear threshold."""
    df = train_scores if isinstance(train_scores, pd.DataFrame) else pd.DataFrame(train_scores)
    if params_col not in df or score_col not in df or not chosen:
        return False
    def same(a, b):
        try:
            v = a == b
            return bool(v) if np.ndim(v) == 0 else bool(np.all(v))
        except Exception:
            return False
    rows = []
    for _, row in df.iterrows():
        params = row[params_col]
        if isinstance(params, dict):
            rows.append((params, row[score_col]))
    if not any(all(same(p.get(k), v) for k, v in chosen.items()) for p, _ in rows):
        return False
    neighbours = [score for p, score in rows
                  if sum(not same(p.get(k), v) for k, v in chosen.items()) == 1
                  and all(k in chosen for k in p)]
    return bool(neighbours) and all(np.isfinite(float(s)) and float(s) >= threshold for s in neighbours)
