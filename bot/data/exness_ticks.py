"""Exness tick archive -> monthly parquet cache.

Source (PLAN.md, "Facts checked"):
    https://ticks.ex2archive.com/ticks/<SYMBOL>/<YYYY>/<MM>/Exness_<SYMBOL>_<YYYY>_<MM>.zip
one CSV per month with columns "Exness","Symbol","Timestamp","Bid","Ask" (UTC, ms, 'Z' suffix,
variable number of fractional digits).

The server is slow per connection (~20 KB/s) but supports HTTP ranges, so each month is fetched
as N parallel byte ranges. Partial range files are kept between runs (resumable); a finished
month is written as data/ticks/<SYMBOL>/YYYY-MM.parquet (columns ts [ms, UTC], bid, ask), with
provenance (source URL, zip size + sha256, rows dropped, download time) in the parquet metadata.
The zip is deleted afterwards unless --keep-zip.

    python -m bot.data.exness_ticks --symbols XAUUSDm EURUSDm --start 2021-01 --end 2026-10
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE = ROOT / "data" / "ticks"
BASE_URL = "https://ticks.ex2archive.com/ticks"
USER_AGENT = "trading-bot-tick-downloader/1.0"
TS_TYPE = pa.timestamp("ms", tz="UTC")
SCHEMA = pa.schema([("ts", TS_TYPE), ("bid", pa.float64()), ("ask", pa.float64())])


# ------------------------------------------------------------------ naming
def iter_months(start: str, end: str) -> list[tuple[int, int]]:
    """'YYYY-MM' .. 'YYYY-MM' inclusive -> [(year, month), ...]."""
    y, m = map(int, start.split("-")[:2])
    ye, me = map(int, end.split("-")[:2])
    out = []
    while (y, m) <= (ye, me):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def month_url(symbol: str, year: int, month: int) -> str:
    return f"{BASE_URL}/{symbol}/{year:04d}/{month:02d}/Exness_{symbol}_{year:04d}_{month:02d}.zip"


def parquet_path(cache_dir: Path | str, symbol: str, year: int, month: int) -> Path:
    return Path(cache_dir) / symbol / f"{year:04d}-{month:02d}.parquet"


# ------------------------------------------------------------------ parsing + cleaning
def read_exness_csv(f) -> pa.Table:
    """Exness CSV (path or binary file object) -> Table(ts timestamp[ms, UTC], bid, ask), file order."""
    df = pd.read_csv(f, usecols=["Timestamp", "Bid", "Ask"], dtype={"Timestamp": str, "Bid": "float64", "Ask": "float64"},
                     engine="c")
    ts = pd.to_datetime(df["Timestamp"], utc=True, format="ISO8601").astype("datetime64[ms, UTC]")
    return pa.table({"ts": pa.array(ts, type=TS_TYPE),
                     "bid": pa.array(df["Bid"].to_numpy(), type=pa.float64()),
                     "ask": pa.array(df["Ask"].to_numpy(), type=pa.float64())}, schema=SCHEMA)


@dataclass
class CleanReport:
    rows_in: int = 0
    rows_out: int = 0
    dropped_bad_quote: int = 0    # bid/ask <= 0, NaN, or ask < bid
    dropped_bad_ts: int = 0       # unparseable / null timestamps
    resorted: bool = False        # file was not in time order (stable sort applied)

    @property
    def rows_dropped(self) -> int:
        return self.dropped_bad_quote + self.dropped_bad_ts


def clean_ticks(table: pa.Table) -> tuple[pa.Table, CleanReport]:
    """Drop impossible quotes; stable-sort by time (ticks sharing a timestamp keep file order).
    Exact duplicates are kept (they may be genuine repeated quotes); the quality report counts them."""
    rep = CleanReport(rows_in=table.num_rows)
    bid, ask, ts = table["bid"], table["ask"], table["ts"]
    good_ts = pc.is_valid(ts)
    good_q = pc.and_kleene(pc.and_kleene(pc.greater(bid, 0), pc.greater(ask, 0)),
                           pc.greater_equal(ask, bid))
    good_q = pc.and_kleene(good_q, pc.and_kleene(pc.is_finite(bid), pc.is_finite(ask)))
    good_q = pc.fill_null(good_q, False)
    rep.dropped_bad_ts = int(pc.sum(pc.invert(good_ts)).as_py() or 0)
    keep = pc.and_(good_ts, good_q)
    rep.dropped_bad_quote = table.num_rows - rep.dropped_bad_ts - int(pc.sum(keep).as_py() or 0)
    t = table.filter(keep)
    ts_ms = t["ts"].to_numpy().astype("datetime64[ms]").astype(np.int64) if t.num_rows else np.array([], np.int64)
    if len(ts_ms) > 1 and (np.diff(ts_ms) < 0).any():
        rep.resorted = True
        t = t.take(pa.array(np.argsort(ts_ms, kind="stable")))
    rep.rows_out = t.num_rows
    return t.cast(SCHEMA), rep


# ------------------------------------------------------------------ ranged, resumable download
def _request(url: str, method: str = "GET", headers: dict | None = None) -> urllib.request.Request:
    return urllib.request.Request(url, method=method, headers={"User-Agent": USER_AGENT, **(headers or {})})


def _head(url: str, timeout: float) -> tuple[int, bool]:
    with urllib.request.urlopen(_request(url, "HEAD"), timeout=timeout) as r:
        size = int(r.headers.get("Content-Length") or 0)
        ranges = r.headers.get("Accept-Ranges", "").lower() == "bytes"
    return size, ranges


def _fetch_range(url: str, part: Path, start: int, end: int, timeout: float, retries: int) -> None:
    """Download bytes [start, end] into `part`, resuming from what is already there."""
    want = end - start + 1
    for attempt in range(retries + 1):
        have = part.stat().st_size if part.exists() else 0
        if have == want:
            return
        if have > want:            # corrupt leftover: restart this range
            part.unlink()
            have = 0
        try:
            req = _request(url, headers={"Range": f"bytes={start + have}-{end}"})
            with urllib.request.urlopen(req, timeout=timeout) as r, part.open("ab") as f:
                if r.status != 206:
                    raise IOError(f"server ignored the range request (HTTP {r.status})")
                shutil.copyfileobj(r, f, 1 << 16)
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            if attempt == retries:
                raise IOError(f"range {start}-{end} of {url}: {e}") from e
            time.sleep(min(60, 2 ** attempt))
    if part.stat().st_size != want:
        raise IOError(f"range {start}-{end} of {url}: got {part.stat().st_size} of {want} bytes")


def download_zip(url: str, dest: Path, workers: int = 8, timeout: float = 120.0, retries: int = 5) -> Path:
    """Parallel ranged download of `url` to `dest` (resumable via dest.partN files)."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    size, ranges = _head(url, timeout)
    if size <= 0:
        raise IOError(f"{url}: no Content-Length")
    n = max(1, min(workers, size // (256 * 1024) or 1)) if ranges else 1
    bounds = [(i * size // n, (i + 1) * size // n - 1) for i in range(n)]
    parts = [dest.with_name(f"{dest.name}.part{i}") for i in range(n)]
    if not ranges:      # whole file in one go (no resume possible)
        parts[0].unlink(missing_ok=True)
        with urllib.request.urlopen(_request(url), timeout=timeout) as r, parts[0].open("wb") as f:
            shutil.copyfileobj(r, f, 1 << 16)
    else:
        with ThreadPoolExecutor(n) as ex:
            list(ex.map(lambda a: _fetch_range(url, *a, timeout, retries),
                        [(p, s, e) for p, (s, e) in zip(parts, bounds)]))
    tmp = dest.with_name(dest.name + ".tmp")
    with tmp.open("wb") as out:
        for p in parts:
            with p.open("rb") as f:
                shutil.copyfileobj(f, out, 1 << 20)
    if tmp.stat().st_size != size:
        tmp.unlink()
        raise IOError(f"{url}: assembled {tmp.stat().st_size} bytes, expected {size}")
    os.replace(tmp, dest)
    for p in parts:
        p.unlink(missing_ok=True)
    return dest


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def zip_to_parquet(zpath: Path, out: Path, provenance: dict) -> CleanReport:
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if len(names) != 1:
            raise IOError(f"{zpath}: expected one CSV, found {names}")
        with z.open(names[0]) as f:
            table, rep = clean_ticks(read_exness_csv(f))
    meta = {**provenance, **asdict(rep), "rows_dropped": rep.rows_dropped, "csv_name": names[0]}
    table = table.replace_schema_metadata({b"exness_provenance": json.dumps(meta).encode()})
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, out)          # atomic: readers never see a half-written month
    return rep


def provenance_of(path: Path) -> dict:
    meta = pq.read_schema(path).metadata or {}
    raw = meta.get(b"exness_provenance")
    return json.loads(raw) if raw else {}


def download_month(symbol: str, year: int, month: int, cache_dir: Path = DEFAULT_CACHE,
                   workers: int = 8, keep_zip: bool = False, force: bool = False) -> Path:
    out = parquet_path(cache_dir, symbol, year, month)
    if out.exists() and not force:
        return out
    url = month_url(symbol, year, month)
    zpath = Path(cache_dir) / "_zips" / symbol / Path(url).name
    if force:                      # re-download, never rebuild from an old archive (Copilot review)
        for old in [zpath, *zpath.parent.glob(zpath.name + ".part*")]:
            old.unlink(missing_ok=True)
    download_zip(url, zpath, workers)
    prov = {"source_url": url, "zip_bytes": zpath.stat().st_size, "zip_sha256": _sha256(zpath),
            "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    zip_to_parquet(zpath, out, prov)
    if not keep_zip:
        zpath.unlink()
    return out


# ------------------------------------------------------------------ reading the cache
def _empty_ticks() -> pd.DataFrame:
    return pd.DataFrame({"bid": pd.Series(dtype="float64"), "ask": pd.Series(dtype="float64")},
                        index=pd.DatetimeIndex([], tz="UTC", name="ts"))


def load_ticks(symbol: str, start, end, cache_dir: Path = DEFAULT_CACHE) -> pd.DataFrame:
    """Cached ticks with start <= ts < end (naive = UTC), indexed by ts. Missing months raise."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    s = s.tz_localize("UTC") if s.tzinfo is None else s.tz_convert("UTC")
    e = e.tz_localize("UTC") if e.tzinfo is None else e.tz_convert("UTC")
    if e <= s:
        return _empty_ticks()
    last = e - pd.Timedelta(milliseconds=1)
    frames = []
    for y, m in iter_months(f"{s.year}-{s.month:02d}", f"{last.year}-{last.month:02d}"):
        p = parquet_path(cache_dir, symbol, y, m)
        if not p.exists():
            raise FileNotFoundError(f"{p} not cached: python -m bot.data.exness_ticks --symbols {symbol} "
                                    f"--start {y:04d}-{m:02d} --end {y:04d}-{m:02d}")
        frames.append(pq.read_table(p).to_pandas())
    df = pd.concat(frames, ignore_index=True).set_index("ts")
    return df[(df.index >= s) & (df.index < e)]


# ------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Download Exness tick history into the parquet cache.")
    ap.add_argument("--symbols", nargs="+", required=True)
    ap.add_argument("--start", required=True, help="YYYY-MM")
    ap.add_argument("--end", required=True, help="YYYY-MM (inclusive)")
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--workers", type=int, default=8, help="parallel byte ranges per file")
    ap.add_argument("--months-parallel", type=int, default=2, help="months downloaded at once")
    ap.add_argument("--keep-zip", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-download months already cached")
    a = ap.parse_args(argv)
    jobs = [(s, y, m) for s in a.symbols for y, m in iter_months(a.start, a.end)]
    failures = []

    def one(job):
        s, y, m = job
        t0 = time.time()
        try:
            p = download_month(s, y, m, a.cache, a.workers, a.keep_zip, a.force)
            prov = provenance_of(p)
            print(f"ok   {s} {y:04d}-{m:02d} rows={prov.get('rows_out', '?')} dropped={prov.get('rows_dropped', '?')} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        except Exception as e:  # noqa: BLE001 - report every month, keep going
            failures.append((s, y, m, str(e)))
            print(f"FAIL {s} {y:04d}-{m:02d}: {e}", flush=True)

    with ThreadPoolExecutor(max(1, a.months_parallel)) as ex:
        list(ex.map(one, jobs))
    print(f"{len(jobs) - len(failures)} ok, {len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
