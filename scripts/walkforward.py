r"""Walk-forward validation for ORB, pullback, and daily-pivot strategies.

    .venv\Scripts\python.exe scripts\walkforward.py --strategy orb --symbol XAUUSDm --session london
    .venv\Scripts\python.exe scripts\walkforward.py --strategy pullback --symbol XAUUSDm --session new_york
    .venv\Scripts\python.exe scripts\walkforward.py --strategy pivot --symbol XAUUSDm --session london --mode fade

Development data only (2021-01 .. 2026-04); the holdout from settings is never touched.
Research runs disable the drawdown kill switch so the full trade distribution is measured;
the gate then requires max drawdown <= the live kill-switch level instead.
Every backtest is recorded in reports/trials.jsonl (roles train/test/stress).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bot.backtest.runner import backtest, utc  # noqa: E402
from bot.config import load_settings  # noqa: E402
from bot.strategies.daily_trend import DailyTrend  # noqa: E402
from bot.strategies.orb import OpeningRangeBreakout  # noqa: E402
from bot.strategies.pullback import TrendPullback  # noqa: E402
from bot.strategies.pivot import DailyPivot  # noqa: E402
from bot.validation.approval import write_gate_record  # noqa: E402
from bot.validation.gate import evaluate_gate  # noqa: E402
from bot.validation.trial_log import DEFAULT_TRIAL_LOG, count_trials, log_trial  # noqa: E402
from bot.validation.walkforward import make_folds, walk_forward  # noqa: E402

ORB_GRID = {"range_minutes": [15, 30, 60], "tp_r": [1.0, 1.5, 2.0], "stop": ["opposite", "mid"]}
PULLBACK_GRID = {"fast_ema": [20, 34], "htf_ema": [50, 100], "tp_r": [1.5, 2.0]}
PIVOT_GRID = {}
TREND_GRID = {"lookback": [20, 60, 120], "stop_atr": [0.75, 1.5]}   # written down before any run, 2026-11-30
GRID = ORB_GRID

STRATEGY_GRIDS = {
    "orb": ORB_GRID,
    "pullback": PULLBACK_GRID,
    "pivot": PIVOT_GRID,
    "trend": TREND_GRID,
}


class WalkForwardArgumentParser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None):
        parsed = super().parse_args(args, namespace)
        if parsed.strategy == "pivot" and parsed.mode is None:
            self.error("--mode is required when --strategy pivot")
        if parsed.strategy != "pivot" and parsed.mode is not None:
            self.error("--mode is pivot-only")
        if parsed.train_months <= 0:
            self.error("--train-months must be positive")
        if not parsed.equity > 0:
            self.error("--equity must be positive")
        if parsed.test_months <= 0:
            self.error("--test-months must be positive")
        return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = WalkForwardArgumentParser()
    parser.add_argument("--strategy", required=True, choices=["orb", "pullback", "pivot", "trend"])
    parser.add_argument("--symbol", default="XAUUSDm")
    parser.add_argument("--session", default="new_york", choices=["london", "new_york"])
    parser.add_argument("--mode", choices=["fade", "breakout"], help="required for pivot")
    parser.add_argument("--equity", type=float, default=10_000.0,
                        help="starting equity; too small and trades below the minimum lot are skipped")
    parser.add_argument("--train-months", type=int, default=24)
    parser.add_argument("--test-months", type=int, default=6)
    return parser


def get_strategy_grid(strategy: str) -> dict:
    if strategy not in STRATEGY_GRIDS:
        raise ValueError(f"unknown strategy: {strategy}")
    return STRATEGY_GRIDS[strategy]


def count_grid_combinations(param_grid: dict) -> int:
    if not param_grid:
        return 1
    return int(math.prod(len(values) for values in param_grid.values()))


def make_strategy_class(strategy: str, symbol: str, session: str,
                        mode: str | None = None) -> Callable[..., object]:
    if strategy == "orb":
        class ORB(OpeningRangeBreakout):
            def __init__(self, **params):
                super().__init__(symbols=[symbol], session=session, **params)
        return ORB

    if strategy == "pullback":
        class PULLBACK(TrendPullback):
            def __init__(self, **params):
                super().__init__(symbols=[symbol], session=session, **params)
        return PULLBACK

    if strategy == "trend":                # one entry time per day: the session argument is not used
        class TREND(DailyTrend):
            def __init__(self, **params):
                super().__init__(symbols=[symbol], **params)
        return TREND

    if strategy == "pivot":
        if mode not in ("fade", "breakout"):
            raise ValueError("pivot requires --mode fade or --mode breakout")
        class PIVOT(DailyPivot):
            def __init__(self, **params):
                super().__init__(symbols=[symbol], session=session, mode=mode, **params)
        return PIVOT

    raise ValueError(f"unknown strategy: {strategy}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)   # WalkForwardArgumentParser validates

    live = load_settings()
    research = copy.deepcopy(live)
    research["risk"]["max_drawdown_pct"] = 100.0
    stress = copy.deepcopy(research)
    stress["execution"]["spread_mult"] = 1.5
    stress["execution"]["latency_ms"] = live["execution"]["latency_ms"] + 250

    holdout = live["validation"]["holdout_start"]
    folds = make_folds(live["validation"]["data_start"], holdout, args.train_months,
                       args.test_months, args.test_months, 5, holdout)
    symbol, session = args.symbol, args.session
    strategy_cls = make_strategy_class(args.strategy, symbol, session, args.mode)
    param_grid = get_strategy_grid(args.strategy)

    trial_name = {"pivot": "daily_pivot", "trend": "daily_trend"}.get(args.strategy, args.strategy)
    output_name = args.strategy
    output_suffix = f"_{args.mode}" if args.strategy == "pivot" else ""
    label = f"{output_name.upper()} {symbol} {session}"
    if args.strategy == "pivot":
        label = f"DAILY PIVOT {symbol} {session} {args.mode}"

    def run_backtest(strategy, symbols, start, end, settings):
        """The trend needs up to 120 trading days of history before `start`; ticks begin 2020-11."""
        days = 30
        if args.strategy == "trend":
            days = max(30, min(240, (utc(start) - utc("2020-11-02")).days - 3))
        return backtest(strategy, symbols, start, end, settings=settings, warmup_days=days, equity=args.equity)

    t0 = time.time()
    print(f"{symbol} {session}: {len(folds)} folds x {count_grid_combinations(param_grid)} params",
          flush=True)
    wf = walk_forward(strategy_cls, param_grid, [symbol], folds, objective="profit_factor",
                      min_train_trades=30, settings=research, backtest_fn=run_backtest)

    stress_pnl = 0.0
    for _, fold in wf.per_fold.iterrows():
        chosen = fold["chosen_params"]
        if not isinstance(chosen, dict):
            continue
        strategy = strategy_cls(**chosen)
        result, summary = run_backtest(strategy, [symbol], fold["test_start"], fold["test_end"],
                                       settings=stress)
        log_trial(strategy, [symbol], fold["test_start"], fold["test_end"], "stress", summary,
                  settings_overrides={"spread_mult": 1.5,
                                      "latency_ms": stress["execution"]["latency_ms"]})
        stress_pnl += float(result.trades["pnl"].sum()) if len(result.trades) else 0.0
    stress_summary = {"return_pct": 100 * stress_pnl / args.equity}

    gate = evaluate_gate(wf, stress_summary, stress_settings=stress, base_settings=research,
                         max_drawdown_pct=live["risk"]["max_drawdown_pct"],
                         n_trials=max(count_trials(trial_name), 1))

    out = ROOT / "reports" / f"wf_{output_name}_{symbol}_{session}{output_suffix}"
    if args.equity != 10_000:
        out = out.with_name(f"{out.name}_equity{args.equity:.0f}")
    out.parent.mkdir(exist_ok=True)
    write_gate_record(out.with_name(f"gate_{out.name}.json"), strategy_cls, wf.per_fold, gate, live)
    wf.per_fold.to_csv(f"{out}_folds.csv", index=False)
    wf.oos_trades.to_csv(f"{out}_oos_trades.csv", index=False)
    wf.train_scores.to_csv(f"{out}_train_scores.csv", index=False)

    trades = wf.oos_trades
    pooled = {}
    if len(trades):
        wins = trades.pnl[trades.pnl > 0].sum()
        losses = -trades.pnl[trades.pnl < 0].sum()
        pooled = {
            "oos_trades": len(trades),
            "oos_net_usd": round(float(trades.pnl.sum()), 2),
            "oos_pf": round(float(wins / losses), 3) if losses else None,
            "oos_win_rate": round(float((trades.pnl > 0).mean()), 3),
            "oos_avg_r": round(float(trades.r.mean()), 3),
        }
    text = "\n".join([
        f"# Walk-forward: {label}   ({time.time() - t0:.0f}s, trial log {DEFAULT_TRIAL_LOG})",
        "",
        wf.per_fold[["fold_id", "test_start", "test_end", "chosen_params", "train_objective",
                     "test_trades", "test_profit_factor", "test_return_pct",
                     "test_max_dd_mtm_pct"]].to_string(index=False),
        "",
        f"pooled OOS: {json.dumps(pooled)}",
        f"stress (spread x1.5, +250ms): {stress_summary}",
        "",
        gate.text,
    ])
    Path(f"{out}_report.txt").write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
