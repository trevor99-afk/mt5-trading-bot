"""Load settings.toml and symbols.toml into typed objects."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
RISK_PER_TRADE_HARD_CAP_PCT = 2.0


@dataclass(frozen=True)
class SymbolSpec:
    name: str
    contract_size: float
    digits: int
    point: float
    volume_min: float
    volume_step: float
    volume_max: float
    profit_currency: str
    margin_currency: str
    verified: bool = False
    description: str = ""


def load_symbols(path: Path = CONFIG_DIR / "symbols.toml") -> dict[str, SymbolSpec]:
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    return {name: SymbolSpec(name=name, **vals) for name, vals in raw.items()}


def load_settings(path: Path = CONFIG_DIR / "settings.toml") -> dict:
    s = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    risk = s["risk"]["risk_per_trade_pct"]
    if not 0 < risk <= RISK_PER_TRADE_HARD_CAP_PCT:
        raise ValueError(f"risk_per_trade_pct={risk} outside (0, {RISK_PER_TRADE_HARD_CAP_PCT}]")
    return s
