"""Replace a file on Windows although another program has it open for a moment.

Indexers and virus scans open a file right after it was written; os.replace then fails with
"Access is denied" for some milliseconds. Retry briefly, then give up (an open trade must not wait).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

RETRY_S = 1.0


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
