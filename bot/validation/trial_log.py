"""Append-only audit log for every validation backtest."""

from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if os.name == "nt":
    import msvcrt
else:
    import fcntl

LOCK_TIMEOUT_S = 30.0

# anchored to the project root, so runs from any working directory share one log
DEFAULT_TRIAL_LOG = Path(__file__).resolve().parents[2] / "reports" / "trials.jsonl"
ROLES = {"explore", "train", "test", "stress", "holdout"}
METRIC_KEYS = (
    "trades", "return_pct", "profit_factor", "max_dd_mtm_pct", "sharpe_daily_ann", "avg_r", "sharpe_r",
)


def _json_value(value: Any):
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def code_fingerprint(root: Path | None = None) -> str:
    """SHA-256 over sorted relative paths and bytes of all Python files under bot/."""
    root = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    bot = root / "bot"
    digest = hashlib.sha256()
    for path in sorted(bot.rglob("*.py")):
        if not path.is_file():
            continue
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


@contextmanager
def _locked(path: Path):
    """Exclusive lock shared by every process using this log (walk-forward, study, lab), so no one
    writes or reads a half-written line. Not re-entrant."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(path.name + ".lock"), "a+b") as f:
        deadline = time.monotonic() + LOCK_TIMEOUT_S
        while True:
            try:
                if os.name == "nt":
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"{path.name} is locked by another process") from exc
                time.sleep(0.02)
        try:
            yield
        finally:
            if os.name == "nt":
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f, fcntl.LOCK_UN)


def load_trials(path: Path = DEFAULT_TRIAL_LOG) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with _locked(path):
        return _read(path)


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid trial log JSON at {path}:{line_no}") from exc
    return records


def count_trials(strategy_name: str | None = None, path: Path = DEFAULT_TRIAL_LOG) -> int:
    trials = load_trials(path)
    if strategy_name is None:
        return len(trials)
    return sum(t.get("strategy", {}).get("name") == strategy_name for t in trials)


def log_trial(strategy, symbols, start, end, role: str, metrics: dict,
              settings_overrides: dict | None = None, path: Path = DEFAULT_TRIAL_LOG,
              force: bool = False, run_id: str | None = None, fingerprint: str | None = None) -> dict:
    """Append one run. Holdout is single-use per strategy name unless explicitly forced.

    run_id: identity of a deterministic run (same inputs and code). If a record with it exists, that
    record is returned and nothing is appended, whichever process wrote it.
    fingerprint: of the code that computed the run, if the caller noted it before the files on disk
    could change (long-running programs); default: the files on disk now."""
    if role not in ROLES:
        raise ValueError(f"role must be one of {sorted(ROLES)}")
    description = strategy.describe() if hasattr(strategy, "describe") else dict(strategy)
    name = description.get("name")
    record = {
        "utc_time": datetime.now(timezone.utc).isoformat(),
        "strategy": _json_value(description),
        "symbols": list(symbols),
        "period": {"start": _json_value(start), "end": _json_value(end)},
        "role": role,
        "metrics": {k: _json_value(metrics.get(k)) for k in METRIC_KEYS},
        "settings_overrides": _json_value(settings_overrides or {}),
        "code_fingerprint": fingerprint or code_fingerprint(),
    }
    if run_id is not None:
        record["run_id"] = run_id
    line = json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
    path = Path(path)
    with _locked(path):             # check and append are one step for every process
        if role == "holdout" and not force and any(
            t.get("role") == "holdout" and t.get("strategy", {}).get("name") == name
            for t in _read(path)
        ):
            raise ValueError(f"holdout already used for strategy {name!r}; pass force=True to override")
        if run_id is not None:
            for t in _read(path):
                if t.get("run_id") == run_id:
                    return t
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
    return record
