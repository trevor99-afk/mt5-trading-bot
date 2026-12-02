"""2026-11-30: the paper bot crashed because another program held risk.json open for a moment (WinError 5)."""

import json
import os
import threading
import time

import pytest

from bot.live.open_ledger import OpenLedger
from bot.risk.engine import RiskState

pytestmark = pytest.mark.skipif(os.name != "nt", reason="only Windows refuses to replace an open file")


def hold_open(path, seconds):
    ready = threading.Event()

    def run():
        with open(path):                                  # what an indexer or a virus scan does
            ready.set()
            time.sleep(seconds)
    th = threading.Thread(target=run, daemon=True)
    th.start()
    ready.wait()
    return th


def test_risk_state_is_saved_although_another_program_reads_it(tmp_path):
    p = tmp_path / "risk.json"
    RiskState(peak_equity=1.0).save(p)
    th = hold_open(p, 0.3)
    RiskState(peak_equity=2.0, killed=True).save(p)
    th.join()
    assert RiskState.load(p).killed


def test_a_file_held_for_long_is_an_error_and_keeps_the_old_content(tmp_path):
    p = tmp_path / "risk.json"
    RiskState(peak_equity=1.0).save(p)
    th = hold_open(p, 2.5)
    t = time.monotonic()
    with pytest.raises(PermissionError):
        RiskState(peak_equity=2.0).save(p)
    assert time.monotonic() - t < 2.0                     # bounded: an open trade must not wait for it
    th.join()
    assert RiskState.load(p).peak_equity == 1.0


def test_the_order_record_is_saved_although_another_program_reads_it(tmp_path):
    led = OpenLedger(tmp_path)
    led.path.write_text("{}")
    th = hold_open(led.path, 0.3)
    led.begin("a", "XAUUSDm", 1.0, 0.0)
    th.join()
    assert json.loads(led.path.read_text())["sid"] == "a"


def test_signals_seen_is_saved_although_another_program_reads_it(tmp_path):
    from test_live_trader import T, make
    lt, br, ex = make(tmp_path, T("2025-01-15 15:00:05"))
    lt.save()
    th = hold_open(lt.seen_path, 0.3)
    lt.seen.add("x")
    lt.save()
    th.join()
    assert json.loads(lt.seen_path.read_text()) == ["x"]


def test_scalper_writes_its_state_only_when_it_changed(tmp_path, monkeypatch):
    from test_paper_bot import make, run
    sc, br, clk = make(tmp_path)
    writes = []
    real = RiskState.save
    monkeypatch.setattr(RiskState, "save", lambda self, p, **k: (writes.append(1), real(self, p, **k)))
    run(sc, clk, 2)
    assert sc.stats["trades"] >= 1 and 1 <= len(writes) <= sc.stats["trades"] + 3
    assert RiskState.load(sc.risk_path) == sc.risk.state


def test_scalper_retries_a_failed_write(tmp_path, monkeypatch):
    """The LIVE class must not hide a failed write (the paper bot does, on purpose)."""
    from test_paper_bot import make, paper
    sc, br, clk = make(tmp_path)
    save = lambda: paper.Scalper.save(sc)
    real = RiskState.save
    monkeypatch.setattr(RiskState, "save", lambda self, p, **k: (_ for _ in ()).throw(PermissionError("held")))
    with pytest.raises(PermissionError):
        save()
    monkeypatch.setattr(RiskState, "save", real)
    save()                                                # the failed state was not remembered as saved
    assert RiskState.load(sc.risk_path) == sc.risk.state
