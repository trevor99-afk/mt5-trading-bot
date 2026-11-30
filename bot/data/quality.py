"""Tick-quality report per symbol and month (M1 quality gate).

Holes are gaps between consecutive ticks of the SAME trading day (day boundary = 17:00 New York
rollover), so the daily break and weekends are not holes; the longest gap that spans a day
boundary is reported separately (max_rollover_gap_min).

    python -m bot.data.quality --symbols XAUUSDm EURUSDm --start 2021-01 --end 2026-10
writes reports/quality_<SYMBOL>.csv and .txt.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from bot.data.exness_ticks import DEFAULT_CACHE, iter_months, parquet_path, provenance_of
from bot.sessions import trading_days_of

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
HOLE_MIN = 5.0
COLUMNS = ["symbol", "month", "status", "rows_dropped", "ticks", "trading_days", "spread_median",
           "spread_p99", "spread_max", "exact_duplicates", "shared_timestamps", "holes_over_5min",
           "max_hole_min", "max_ticks_per_sec", "max_rollover_gap_min"]


def month_quality(df: pd.DataFrame, hole_min: float = HOLE_MIN, prev_ts=None) -> dict:
    """df: columns ts (UTC), bid, ask, in stored order (or a ts index). prev_ts: the previous
    month's last tick, so a hole spanning the month boundary is measured (Copilot review)."""
    if "ts" not in df.columns:
        df = df.reset_index()
    n = len(df)
    if n == 0:
        return {"ticks": 0, "trading_days": 0, "spread_median": np.nan, "spread_p99": np.nan,
                "spread_max": np.nan, "exact_duplicates": 0, "shared_timestamps": 0,
                "holes_over_5min": 0, "max_hole_min": 0.0, "max_ticks_per_sec": 0,
                "max_rollover_gap_min": 0.0}
    ts = pd.DatetimeIndex(df["ts"]).tz_convert("UTC")
    t = ts.as_unit("ns").asi8
    spread = (df["ask"] - df["bid"]).to_numpy(np.float64)
    gts = ts
    if prev_ts is not None:          # gaps only: counts and spreads stay this month's
        gts = pd.DatetimeIndex([pd.Timestamp(prev_ts).tz_convert("UTC")]).append(ts)
    days = np.asarray(trading_days_of(gts))
    gap_min = np.diff(gts.as_unit("ns").asi8) / 60e9
    d0, d1 = pd.DatetimeIndex(days[:-1]), pd.DatetimeIndex(days[1:])
    same_day = d1 == d0
    # the normal weekend close (Friday's trading day -> Monday's) is not a rollover gap
    weekend = (d0.day_of_week == 4) & (d1.day_of_week == 0) & ((d1 - d0).days == 3)
    in_day, across = gap_min[same_day], gap_min[~same_day & ~weekend]
    days = days[1:] if prev_ts is not None else days
    dup = df.duplicated(subset=["ts", "bid", "ask"]).to_numpy()
    same_ts = np.r_[False, t[1:] == t[:-1]]
    sec = t // 10**9
    return {
        "ticks": n,
        "trading_days": int(len(set(days))),
        "spread_median": float(np.median(spread)),
        "spread_p99": float(np.quantile(spread, 0.99)),
        "spread_max": float(spread.max()),
        "exact_duplicates": int(dup.sum()),
        "shared_timestamps": int((same_ts & ~dup).sum()),   # same ms, different quote
        "holes_over_5min": int((in_day > hole_min).sum()),
        "max_hole_min": float(in_day.max()) if len(in_day) else 0.0,
        "max_ticks_per_sec": int(np.unique(sec, return_counts=True)[1].max()),
        "max_rollover_gap_min": float(across.max()) if len(across) else 0.0,
    }


def symbol_report(symbol: str, start: str, end: str, cache_dir: Path = DEFAULT_CACHE) -> pd.DataFrame:
    rows, prev_ts = [], None
    for y, m in iter_months(start, end):
        p = parquet_path(cache_dir, symbol, y, m)
        row = {"symbol": symbol, "month": f"{y:04d}-{m:02d}"}
        if not p.exists():
            rows.append({**row, "status": "missing"})
            prev_ts = None
            continue
        df = pq.read_table(p).to_pandas()
        q = month_quality(df, prev_ts=prev_ts)
        prev_ts = df["ts"].iloc[-1] if len(df) else prev_ts
        rows.append({**row, "status": "ok" if q["ticks"] else "empty",
                     "rows_dropped": provenance_of(p).get("rows_dropped"), **q})
    return pd.DataFrame(rows).reindex(columns=COLUMNS)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Tick-quality report from the parquet cache.")
    ap.add_argument("--symbols", nargs="+", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--out", type=Path, default=REPORTS)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    bad = 0
    for sym in a.symbols:
        rep = symbol_report(sym, a.start, a.end, a.cache)
        csv = a.out / f"quality_{sym}.csv"
        rep.to_csv(csv, index=False)
        text = f"\n== {sym} -> {csv.relative_to(ROOT) if csv.is_relative_to(ROOT) else csv}\n" + rep.to_string(index=False)
        (a.out / f"quality_{sym}.txt").write_text(text + "\n", encoding="utf-8")
        print(text)
        bad += int((rep["status"] != "ok").sum())
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
