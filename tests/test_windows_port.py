"""Regressions for the 2026-11-28 Windows move: rebuilt bot/data cache paths (file-backed
TickStore across months, zip -> parquet provenance), the .gitignore that had dropped bot/data/,
and the cross-platform single-instance lock."""

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bot.data.exness_ticks import load_ticks, parquet_path, provenance_of, zip_to_parquet
from bot.data.store import TickStore, ns
from bot.live.trader import try_lock, unlock

ROOT = Path(__file__).resolve().parents[1]


def T(s):
    return pd.Timestamp(s, tz="UTC")


def write_month(cache, symbol, y, m, rows):
    df = pd.DataFrame(rows, columns=["ts", "bid", "ask"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True).astype("datetime64[ms, UTC]")
    p = parquet_path(cache, symbol, y, m)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p)


@pytest.fixture
def cache(tmp_path):
    write_month(tmp_path, "XAU", 2025, 1, [("2025-01-31 21:00", 1.0, 1.1), ("2025-01-31 21:58", 2.0, 2.1)])
    write_month(tmp_path, "XAU", 2025, 2, [("2025-02-02 23:00", 3.0, 3.1), ("2025-02-03 10:00", 4.0, 4.2)])
    return tmp_path


def test_file_backed_store_slices_across_months_and_weekends(cache):
    st = TickStore("XAU", cache_dir=cache, max_months=1)       # forces eviction between months
    ts, bid, ask = st.slice(ns(T("2025-01-31 21:30")), ns(T("2025-02-03 10:00")))
    assert list(bid) == [2.0, 3.0] and ts.dtype == np.int64
    # the weekend: the last quote before Sunday's open is Friday's, one month back
    assert st.last_before(ns(T("2025-02-02 12:00"))) == (ns(T("2025-01-31 21:58")), 2.0, 2.1)
    assert st.last_before(ns(T("2025-01-31 21:00"))) is None
    assert len(st.slice(0, 2**62)[0]) == 4
    assert len(st.slice(ns(T("2024-01-01")), ns(T("2024-06-01")))[0]) == 0


def test_file_backed_store_widens_spread(cache):
    _, bid, ask = TickStore("XAU", cache_dir=cache, spread_mult=2.0).slice(0, 2**62)
    assert bid[-1] == pytest.approx(3.9) and ask[-1] == pytest.approx(4.3)


def test_zip_to_parquet_cleans_and_records_provenance(tmp_path):
    csv = (b'"Exness","Symbol","Timestamp","Bid","Ask"\n'
           b'"exness","XAU","2025-01-02 10:00:00.1Z",2.0,2.1\n'
           b'"exness","XAU","2025-01-02 10:00:00Z",1.0,1.1\n'
           b'"exness","XAU","2025-01-02 10:00:01Z",3.0,2.9\n')
    z = tmp_path / "x.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("Exness_XAU_2025_01.csv", csv)
    out = parquet_path(tmp_path / "ticks", "XAU", 2025, 1)
    rep = zip_to_parquet(z, out, {"source_url": "u"})
    assert rep.rows_dropped == 1 and rep.resorted
    prov = provenance_of(out)
    assert prov["source_url"] == "u" and prov["rows_dropped"] == 1 and prov["rows_out"] == 2
    df = load_ticks("XAU", "2025-01-01", "2025-02-01", cache_dir=tmp_path / "ticks")
    assert list(df["bid"]) == [1.0, 2.0] and str(df.index.tz) == "UTC"
    with pytest.raises(FileNotFoundError):
        load_ticks("XAU", "2025-01-01", "2025-03-01", cache_dir=tmp_path / "ticks")


def test_gitignore_keeps_the_bot_data_source_package():
    lines = [ln.strip() for ln in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()]
    assert "data/" not in lines            # a bare pattern also matches bot/data/
    assert "/data/" in lines


def test_cross_platform_lock_is_exclusive(tmp_path):
    p = tmp_path / "trader.lock"
    a, b = open(p, "a+"), open(p, "a+")
    try:
        assert try_lock(a)
        assert not try_lock(b)            # held by another handle
        unlock(a)
        assert try_lock(b)
    finally:
        unlock(b)
        a.close()
        b.close()


# ---------------------------------------------------------------- Copilot review (2026-11-28) regressions

def test_quality_measures_a_hole_spanning_the_month_boundary():
    from bot.data.quality import month_quality
    feb = pd.DataFrame({"ts": pd.to_datetime(["2025-02-03 10:20", "2025-02-03 10:21"], utc=True),
                        "bid": [1.0, 1.0], "ask": [1.1, 1.1]})
    q = month_quality(feb, prev_ts=T("2025-02-03 10:00"))   # hypothetical: month boundary inside a day
    assert q["holes_over_5min"] == 1 and q["max_hole_min"] == pytest.approx(20)
    assert q["ticks"] == 2 and q["trading_days"] == 1        # the previous tick only adds a gap


def test_quality_weekend_close_is_not_a_rollover_gap():
    from bot.data.quality import month_quality
    df = pd.DataFrame({"ts": pd.to_datetime(["2025-01-17 21:50", "2025-01-19 23:05",   # Fri -> Sun open
                                             "2025-01-20 21:50", "2025-01-21 01:00"],  # Mon -> Tue: 190 min
                                            utc=True), "bid": [1.0] * 4, "ask": [1.1] * 4})
    assert month_quality(df)["max_rollover_gap_min"] == pytest.approx(190)


def test_force_redownload_discards_the_old_zip(tmp_path, monkeypatch):
    import bot.data.exness_ticks as ex
    zdir = tmp_path / "_zips" / "XAU"
    zdir.mkdir(parents=True)
    old = zdir / "Exness_XAU_2025_01.zip"
    old.write_bytes(b"old archive")
    (zdir / "Exness_XAU_2025_01.zip.part0").write_bytes(b"old part")
    seen = {}

    def fake_download(url, dest, workers):
        seen["zip_existed"] = dest.exists()
        seen["parts"] = list(dest.parent.glob(dest.name + ".part*"))
        raise IOError("stop here")

    monkeypatch.setattr(ex, "download_zip", fake_download)
    with pytest.raises(IOError):
        ex.download_month("XAU", 2025, 1, cache_dir=tmp_path, force=True)
    assert seen == {"zip_existed": False, "parts": []}


# ---------------------------------------------------------------- live MT5 on Windows (2026-11-28)

def test_bridge_retries_when_the_response_file_is_still_locked(tmp_path, monkeypatch):
    # Seen live: PermissionError opening bridge/resp/<id>.json right after the EA renamed it
    # (MT5 or Windows Defender still had it open). The client must wait and retry, not crash.
    import pathlib
    import uuid as uuid_mod
    from bot.mt5_bridge import MT5Bridge
    b = MT5Bridge(files_dir=tmp_path, timeout=3.0, poll=0.01)
    rid = "a" * 32
    monkeypatch.setattr(uuid_mod, "uuid4", lambda: type("U", (), {"hex": rid})())
    b.resp_dir.mkdir(parents=True)
    (b.resp_dir / f"{rid}.json").write_text('{"ok": true}', encoding="ascii")
    real = pathlib.Path.read_bytes
    calls = {"n": 0}

    def flaky(self):
        if self.name == f"{rid}.json" and calls["n"] < 2:
            calls["n"] += 1
            raise PermissionError(13, "locked")
        return real(self)

    monkeypatch.setattr(pathlib.Path, "read_bytes", flaky)
    assert b.request("ping") == {"ok": True} and calls["n"] == 2
