r"""Compatibility wrapper for ORB walk-forward validation.

    .venv\Scripts\python.exe scripts\walkforward_orb.py --symbol XAUUSDm --session new_york
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.walkforward import main as walkforward_main  # noqa: E402

GRID = {"range_minutes": [15, 30, 60], "tp_r": [1.0, 1.5, 2.0],
        "stop": ["opposite", "mid"]}


def main() -> int:
    argv = ["--strategy", "orb", *sys.argv[1:]]
    return walkforward_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
