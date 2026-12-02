"""May this exact strategy configuration trade? Only if it passed the COMPLETE validation gate.

scripts/walkforward.py writes reports/gate_*.json after every run. A live entry point asks approved(). Everything
must match: the configuration, every criterion, the cost and risk settings, and the code that produced the result.
Anything missing, unreadable or different means NO. There is no override.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
REQUIRED = ("oos_profit_factor", "oos_trade_count", "trades_per_fold", "fold_return_floor", "max_drawdown",
            "stress_profitable", "parameter_neighbours", "bootstrap_5pct_total_r", "deflated_sharpe")
CODE = ("strategies/*.py", "backtest/*.py", "risk/*.py", "validation/*.py", "sessions.py", "data/bars.py", "data/store.py")


def fingerprint() -> str:
    """Changes whenever the code behind a backtest result changes: the result then no longer counts."""
    h = hashlib.sha256()
    for pattern in CODE:
        for p in sorted((ROOT / "bot").glob(pattern)):
            h.update(p.relative_to(ROOT).as_posix().encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def settings_key(settings: dict) -> str:
    """The costs and risk rules the result was obtained with."""
    part = {"execution": settings.get("execution"), "risk": settings.get("risk"),
            "commission": (settings.get("account") or {}).get("commission_per_lot_side")}
    return hashlib.sha256(json.dumps(part, sort_keys=True, default=str).encode()).hexdigest()


def _plain(x):
    return json.loads(json.dumps(x, default=str))


def write_gate_record(path: Path, strategy_cls, per_fold, report, settings: dict) -> None:
    """One configuration can pass only if the walk-forward chose that same one in every fold."""
    chosen = list(per_fold["chosen_params"]) if len(per_fold) else []
    same = bool(chosen) and all(isinstance(c, dict) and c == chosen[0] for c in chosen)
    rec = {"config": _plain(strategy_cls(**chosen[0]).describe()) if same else None,
           "passed": bool(report.passed) and same,
           "criteria": {k: bool(c.passed) for k, c in report.criteria.items()},
           "note": "" if same else "the folds chose different parameters: no single configuration was tested",
           "fingerprint": fingerprint(), "settings": settings_key(settings)}
    Path(path).write_text(json.dumps(rec, indent=1), encoding="utf-8")


def approved(config: dict, settings: dict, reports: Path = REPORTS) -> tuple[bool, str]:
    want, reasons = _plain(config), []
    for p in sorted(Path(reports).glob("gate_*.json")):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(rec, dict) or rec.get("config") != want:
            continue
        crit = rec.get("criteria")
        crit = crit if isinstance(crit, dict) else {}
        bad = [k for k in REQUIRED if crit.get(k) is not True] + [k for k, v in crit.items() if k not in REQUIRED and v is not True]
        if bad or rec.get("passed") is not True:
            reasons.append(f"{p.name}: failed the validation gate ({', '.join(bad) or 'not passed'})")
        elif rec.get("fingerprint") != fingerprint():
            reasons.append(f"{p.name}: the code changed since it passed the validation gate; run it again")
        elif rec.get("settings") != settings_key(settings):
            reasons.append(f"{p.name}: cost or risk settings changed since it passed the validation gate; run it again")
        else:
            return True, ""
    return False, "; ".join(reasons) or "this exact configuration has not passed the validation gate (scripts/walkforward.py)"
