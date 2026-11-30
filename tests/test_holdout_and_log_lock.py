"""TickStore(until=...) and the trial log shared by several processes (Codex + Copilot review, 2026-11-29)."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bot.data.store import TickStore, ns
from bot.validation import trial_log
from bot.validation.trial_log import load_trials, log_trial

ROOT = Path(__file__).resolve().parents[1]
CUT = "2024-02-01"


def frame(a, b, freq="1h"):
    idx = pd.date_range(a, b, freq=freq, tz="UTC", inclusive="left", unit="ns")
    bid = 1.0 + np.arange(len(idx)) / 1000
    return pd.DataFrame({"bid": bid, "ask": bid + 0.1}, index=idx)


@pytest.fixture(params=["frame", "files"])
def make(request, tmp_path):
    def build(until):
        df = frame("2024-01-30", "2024-02-03")
        if request.param == "frame":
            return TickStore("X", frame=df, until=until)
        d = tmp_path / "X"
        d.mkdir(exist_ok=True)
        for m, part in df.groupby(df.index.strftime("%Y-%m")):
            part.rename_axis("ts").reset_index().to_parquet(d / f"{m}.parquet")
        return TickStore("X", cache_dir=tmp_path, until=until)
    return build


def test_ticks_at_or_after_until_do_not_exist(make):
    full, cut = make(None), make(CUT)
    t = full.slice(0, 2**62)[0]
    assert (t >= ns(CUT)).any()
    assert list(cut.slice(0, 2**62)[0]) == [x for x in t if x < ns(CUT)]
    assert cut.last_before(2**62) == full.last_before(ns(CUT))
    assert len(cut.slice(ns(CUT), 2**62)[0]) == 0
    for i in range(3):
        assert list(cut.slice(0, ns(CUT))[i]) == list(full.slice(0, ns(CUT))[i])


def test_until_inside_a_month(make):
    cut = make("2024-02-01 12:00")
    assert cut.slice(0, 2**62)[0].max() == ns("2024-02-01 11:00")
    assert cut.last_before(2**62)[0] == ns("2024-02-01 11:00")


def test_later_months_are_never_opened(tmp_path):
    d = tmp_path / "X"
    d.mkdir()
    frame("2024-01-30", "2024-02-01").rename_axis("ts").reset_index().to_parquet(d / "2024-01.parquet")
    (d / "2024-02.parquet").write_bytes(b"not parquet: reading it would raise")
    st = TickStore("X", cache_dir=tmp_path, until=CUT)
    assert len(st.slice(0, 2**62)[0]) == 48
    assert st.last_before(2**62)[0] == ns("2024-01-31 23:00")
    assert st._available == [(2024, 1)]
    with pytest.raises(Exception):
        TickStore("X", cache_dir=tmp_path).slice(0, 2**62)


# ------------------------------------------------------------------ trial log
WRITER = """
import sys
from pathlib import Path
from bot.validation.trial_log import log_trial
path, who, n = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
for i in range(n):
    log_trial({"name": "x", "pad": who * 3000}, ["X"], "2020", "2021", "explore", {"trades": i}, path=path,
              fingerprint="f", run_id=sys.argv[4] if len(sys.argv) > 4 else None)
"""


def start(path, who, n, *extra):
    return subprocess.Popen([sys.executable, "-c", WRITER, str(path), who, str(n), *extra], cwd=ROOT,
                            stderr=subprocess.PIPE, text=True)


def finish(procs):
    for p in procs:
        assert p.wait(timeout=120) == 0, p.stderr.read()


def test_several_processes_lose_and_mix_no_record(tmp_path):
    path = tmp_path / "trials.jsonl"
    procs = [start(path, w, 40) for w in "abcd"]
    while any(p.poll() is None for p in procs):
        load_trials(path)                                  # a reader never sees half a line
    finish(procs)
    rows = load_trials(path)
    assert len(rows) == 160
    for w in "abcd":
        mine = [r["metrics"]["trades"] for r in rows if r["strategy"]["pad"] == w * 3000]
        assert mine == list(range(40))


def test_same_run_id_from_several_processes_is_one_record(tmp_path):
    path = tmp_path / "trials.jsonl"
    finish([start(path, "a", 10, "same") for _ in range(4)])
    assert len(load_trials(path)) == 1


def test_run_id_returns_the_first_record(tmp_path):
    path = tmp_path / "t.jsonl"
    a = log_trial({"name": "x"}, ["X"], "2020", "2021", "explore", {"trades": 1}, path=path, run_id="r")
    b = log_trial({"name": "x"}, ["X"], "2020", "2021", "explore", {"trades": 2}, path=path, run_id="r")
    c = log_trial({"name": "x"}, ["X"], "2020", "2021", "explore", {"trades": 3}, path=path, run_id="s")
    assert b == a and c["metrics"]["trades"] == 3 and len(load_trials(path)) == 2


def test_without_run_id_every_run_is_appended_as_before(tmp_path, monkeypatch):
    monkeypatch.setattr(trial_log, "code_fingerprint", lambda root=None: "disk")
    path = tmp_path / "t.jsonl"
    for _ in range(2):
        r = log_trial({"name": "x"}, ["X"], "2020", "2021", "explore", {"trades": 1}, path=path)
    assert len(load_trials(path)) == 2 and "run_id" not in r and r["code_fingerprint"] == "disk"


def test_held_lock_times_out_and_writes_nothing(tmp_path, monkeypatch):
    path = tmp_path / "t.jsonl"
    log_trial({"name": "x"}, ["X"], "2020", "2021", "explore", {}, path=path)
    monkeypatch.setattr(trial_log, "LOCK_TIMEOUT_S", 0.2)
    with trial_log._locked(path):
        with pytest.raises(TimeoutError):
            log_trial({"name": "x"}, ["X"], "2020", "2021", "explore", {}, path=path)
        with pytest.raises(TimeoutError):
            load_trials(path)
    assert len(load_trials(path)) == 1


def test_lock_is_released_after_an_error(tmp_path, monkeypatch):
    path = tmp_path / "t.jsonl"
    monkeypatch.setattr(trial_log, "LOCK_TIMEOUT_S", 0.2)
    log_trial({"name": "x"}, ["X"], "2020", "2021", "holdout", {}, path=path)
    with pytest.raises(ValueError, match="holdout already used"):
        log_trial({"name": "x"}, ["X"], "2020", "2021", "holdout", {}, path=path)
    assert len(load_trials(path)) == 1


def test_reading_a_missing_log_creates_nothing(tmp_path):
    assert load_trials(tmp_path / "none" / "t.jsonl") == []
    assert list(tmp_path.iterdir()) == []
