"""Write-ahead record of the one open order whose outcome is not proven yet.

An open can be executed although the bot never gets an answer (timeout, crash, lost file). So the record
is written to disk BEFORE the order is sent and removed only when the outcome is proven. While it exists,
no program using it may open anything, also after a restart. ExecutorEA's "settle" command first burns the
signal id (an open with that id can never be executed afterwards) and then says what MT5 knows about it.

Outcomes:
  "open"       a position with this id exists
  "closed"     it was filled, and the position is gone again
  "never_sent" ExecutorEA never handed the order to the broker, and now never will
  "not_found"  it was handed to the broker, but MT5 showed nothing in two lookups at least LOOKUP_GAP_S
               apart, the last one HORIZON_S after sending
  None         not proven: stay blocked
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from bot.files import replace_file

HORIZON_S = 600
LOOKUP_GAP_S = 60
FILE_NAME = "unresolved_open.json"


class OpenLedger:
    def __init__(self, state_dir: Path):
        self.path = Path(state_dir) / FILE_NAME
        self.record: dict | None = None
        self._first_clean: float | None = None      # time of the first lookup that found nothing
        if self.path.exists():
            try:
                rec = json.loads(self.path.read_text(encoding="utf-8"))
                assert isinstance(rec, dict) and isinstance(rec["sid"], str)
                rec["expiry"], rec["sent_at"] = float(rec["expiry"]), float(rec["sent_at"])
            except (OSError, ValueError, KeyError, TypeError, AssertionError) as e:
                raise SystemExit(f"{self.path} cannot be read ({type(e).__name__}): an order may be open. "
                                 "Check MT5 for it before doing anything else.")
            self.record = rec

    def begin(self, sid: str, symbol: str, expiry: float, sent_at: float, **extra) -> None:
        """Durably note that `sid` is about to be sent. Raises OSError if that failed: then do not send."""
        if self.record is not None:
            raise RuntimeError(f"order {self.record['sid']} is still unresolved")
        rec = {"sid": sid, "symbol": symbol, "expiry": float(expiry), "sent_at": float(sent_at), **extra}
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(rec))
            f.flush()
            os.fsync(f.fileno())
        replace_file(tmp, self.path)
        self.record, self._first_clean = rec, None

    def clear(self) -> None:
        """The outcome is proven. If the file cannot be removed, the record stays and entries stay blocked."""
        self.path.unlink(missing_ok=True)
        self.record, self._first_clean = None, None

    def settle(self, execu, now: float) -> tuple[str | None, dict]:
        """Ask ExecutorEA (read-only for the market). Does not clear the record; see the module docstring."""
        rec = self.record
        res = execu.send("settle", rec["sid"])
        if res.get("ok") is not True:
            return None, {"why": f"settle failed: {res.get('error')}"}
        try:
            position, pending, deals = int(res["position"]), int(res["pending"]), int(res["deals"])
            sent = res["sent"]
        except (KeyError, TypeError, ValueError):
            return None, {"why": f"unexpected answer {res}"}
        info = {"position": position, "pending": pending, "deals": deals, "sent": sent}
        if position:
            return "open", info
        if pending:
            self._first_clean = None
            return None, {**info, "why": "the order is still pending"}
        if deals:
            return "closed", info
        if sent is False:
            if now > rec["expiry"]:
                return "never_sent", info
            return None, {**info, "why": "waiting for the order's expiry"}
        if self._first_clean is None or now < self._first_clean:
            self._first_clean = now
        if now - rec["sent_at"] >= HORIZON_S and now - self._first_clean >= LOOKUP_GAP_S:
            return "not_found", info
        return None, {**info, "why": f"handed to the broker, nothing in MT5 yet (waiting up to {HORIZON_S} s)"}
