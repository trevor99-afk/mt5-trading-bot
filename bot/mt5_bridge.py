"""Client for mql5/BridgeEA.mq5: request/response files in MT5's MQL5/Files/bridge/.

Read-only: the EA only answers ping/account/quote/spec/positions/orders/history/rates.
Arguments are restricted to [A-Za-z0-9._-] so nothing else can be smuggled into a request.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path

WINE_FILES_DIR = Path.home() / ".mt5" / "drive_c" / "Program Files" / "MetaTrader 5 EXNESS" / "MQL5" / "Files"


def windows_terminals_dir() -> Path:
    return Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "MetaQuotes" / "Terminal"


def default_files_dir() -> Path:
    """MT5's MQL5/Files folder. Override with MT5_FILES_DIR. On Windows each terminal has a data
    folder %APPDATA%/MetaQuotes/Terminal/<id>/; prefer the one whose BridgeEA heartbeat is newest
    (that terminal is running the EA), else the most recently used. On Linux: the Wine prefix."""
    if os.name != "nt":
        return WINE_FILES_DIR
    dirs = list(windows_terminals_dir().glob("*/MQL5/Files"))
    if not dirs:
        return windows_terminals_dir() / "UNKNOWN-set-MT5_FILES_DIR" / "MQL5" / "Files"

    def key(p: Path):
        hb = p / "bridge" / "heartbeat.json"
        return (hb.exists(), hb.stat().st_mtime if hb.exists() else p.stat().st_mtime)
    return max(dirs, key=key)


DEFAULT_FILES_DIR = default_files_dir()
_SAFE = re.compile(r"^[A-Za-z0-9._-]{1,32}$")
TIMEFRAMES = ("M1", "M5", "M15", "M30", "H1", "H4", "D1")


class BridgeError(RuntimeError):
    pass


class MT5Bridge:
    def __init__(self, files_dir: Path | str | None = None, timeout: float = 5.0, poll: float = 0.05):
        self.files_dir = Path(files_dir or os.environ.get("MT5_FILES_DIR") or DEFAULT_FILES_DIR)
        self.req_dir = self.files_dir / "bridge" / "req"
        self.resp_dir = self.files_dir / "bridge" / "resp"
        self.heartbeat = self.files_dir / "bridge" / "heartbeat.json"
        self.timeout, self.poll = timeout, poll

    # ------------------------------------------------------------------ plumbing
    def heartbeat_age(self) -> float | None:
        """Seconds since the EA last wrote its heartbeat (None: EA not running)."""
        try:
            return max(0.0, time.time() - self.heartbeat.stat().st_mtime)
        except FileNotFoundError:
            return None

    def request(self, *parts: str | int) -> dict:
        args = [str(p) for p in parts]
        if not args or not all(_SAFE.match(a) for a in args):
            raise BridgeError(f"invalid request {args!r}: only [A-Za-z0-9._-] arguments are allowed")
        rid = uuid.uuid4().hex
        tmp, req = self.req_dir / f"{rid}.tmp", self.req_dir / f"{rid}.req"
        resp = self.resp_dir / f"{rid}.json"
        try:
            self.req_dir.mkdir(parents=True, exist_ok=True)
            self.resp_dir.mkdir(parents=True, exist_ok=True)
            self._prune()
            tmp.write_text(" ".join(args) + "\n", encoding="ascii")
            tmp.replace(req)                   # the EA only picks up complete *.req files
        except OSError as e:
            raise BridgeError(f"cannot hand the request to MT5: {e}") from e
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            if resp.exists():
                try:
                    raw = resp.read_bytes()
                except PermissionError:        # Windows: MT5 or an antivirus scan still holds the new file
                    time.sleep(self.poll)
                    continue
                try:
                    resp.unlink(missing_ok=True)
                except PermissionError:
                    pass                       # still held: _prune() removes it on a later request
                data = _decode(raw)
                if isinstance(data, dict) and "error" in data:
                    raise BridgeError(str(data["error"]))
                return data
            time.sleep(self.poll)
        try:
            req.unlink(missing_ok=True)        # don't leave a stale request behind
        except OSError:
            pass                               # MT5 or a virus scan holds it: the EA may still execute it
        age = self.heartbeat_age()
        hint = ("BridgeEA is not running: open MT5 and attach BridgeEA to a chart" if age is None or age > 5
                else "BridgeEA is running but did not answer in time")
        raise BridgeError(f"no answer to {args[0]!r} within {self.timeout:.0f}s: {hint}")

    def _prune(self, max_age_s: float = 60.0) -> None:
        """Delete answers nobody collected (the client timed out before the EA replied)."""
        cutoff = time.time() - max_age_s
        for f in self.resp_dir.glob("*.json"):
            try:
                if f.stat().st_mtime < cutoff:
                    f.unlink()
            except (FileNotFoundError, PermissionError):   # gone, or still held on Windows
                pass

    # ------------------------------------------------------------------ commands
    def ping(self) -> dict:
        return self.request("ping")

    def account(self) -> dict:
        return self.request("account")

    def quote(self, symbol: str) -> dict:
        return self.request("quote", symbol)

    def spec(self, symbol: str) -> dict:
        return self.request("spec", symbol)

    def positions(self) -> dict:
        return self.request("positions")

    def orders(self) -> dict:
        return self.request("orders")

    def history(self, days: int = 7) -> dict:
        if not 1 <= int(days) <= 3650:
            raise BridgeError("days must be 1..3650")
        return self.request("history", int(days))

    def rates(self, symbol: str, timeframe: str = "M5", count: int = 100) -> dict:
        if timeframe not in TIMEFRAMES:
            raise BridgeError(f"timeframe must be one of {TIMEFRAMES}")
        if not 1 <= int(count) <= 10000:
            raise BridgeError("count must be 1..10000")
        return self.request("rates", symbol, timeframe, int(count))


def _decode(raw: bytes):
    for enc in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            return json.loads(raw.decode(enc))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    raise BridgeError(f"unreadable answer from BridgeEA: {raw[:80]!r}")
