"""Replace a file on Windows although another program has it open for a moment.

Indexers and virus scans open a file right after it was written; os.replace then fails with
"Access is denied" for some milliseconds. Retry briefly, then give up (an open trade must not wait).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

RETRY_S = 1.0
BLOCKED = "BLOCKED.txt"


def mark_blocked(state_dir: Path, why: str) -> None:
    """A tripped limit could not be saved: leave a note that stops the next start."""
    try:
        (Path(state_dir) / BLOCKED).write_text(why + "\n", encoding="utf-8")
    except OSError:
        pass


def blocked_reason(state_dir: Path) -> str:
    """Not empty: treat the kill switch as tripped (the next start closes everything and refuses to trade)."""
    p = Path(state_dir) / BLOCKED
    return f"BLOCKED: a risk limit was hit but could not be saved ({p})" if p.exists() else ""


def replace_file(tmp: Path | str, path: Path | str, retry_s: float = RETRY_S) -> None:
    end, pause = time.monotonic() + retry_s, 0.01
    while True:
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if time.monotonic() + pause > end:
                raise
            time.sleep(pause)
            pause = min(pause * 2, 0.1)
