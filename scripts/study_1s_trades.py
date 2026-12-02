"""Study: what do ~1-second trades earn or cost on Exness's recorded bid/ask ticks?

Research only (no bot code). Simulates, on the Exness archive ticks of the dev period, the exact
rule the live 1-second bot will use (see PRE-REGISTRATION at the top of
reports/study_1s_trades.txt, written before any result was computed):

  decision every whole second t (UTC); skip if no tick in (t-5s, t] (stale feed)
  spread = ask-bid of last tick <= t; move = mid(last tick <= t) - mid(last tick <= t-lookback)
  momentum: |move| >= k*spread -> side = sign(move); fade: side = -sign(move)
  skip if spread > 3 x median of the 1-s spread samples of the previous hour (>= 300 samples)
  entry: first tick >= t + latency (buy ask / sell bid), expires if > 60 s after t
  exit: first tick >= entry_ts + hold + latency (long at bid, short at ask), or the broker
        stop-loss at entry -/+ 5 x entry spread, filled at the first crossing tick
  one position at a time; next decision at t >= exit_ts + 5 s
  no decisions 16:45-17:10 New York, none Fri 16:30 NY .. Sun 17:10 NY

Usage:
  .venv/Scripts/python.exe scripts/study_1s_trades.py                 # all complete dev months
  .venv/Scripts/python.exe scripts/study_1s_trades.py --every 3       # every 3rd month
  .venv/Scripts/python.exe scripts/study_1s_trades.py --months 2021-01 2025-06 --no-log

Never reads 2026-05 or later (final holdout). Skips files modified in the last 10 minutes
(the background downloader may still be writing). Every run is appended to reports/trials.jsonl
(bot.validation.trial_log) unless --no-log; an identical record already in the log is not
appended twice.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bot.validation.trial_log import DEFAULT_TRIAL_LOG, load_trials, log_trial  # noqa: E402

NS = 1_000_000_000
TICK_DIR = ROOT / "data" / "ticks"
DEV_FIRST, DEV_LAST = (2021, 1), (2026, 4)
HOLDOUT_FIRST = (2026, 5)          # final holdout: never read
MIN_FILE_AGE_S = 600               # skip files written in the last 10 minutes
USD_PER_UNIT = {"XAUUSDm": 1.0, "EURUSDm": 1000.0, "BTCUSDm": 0.01}   # USD per 1.0 price move, 0.01 lot
START_BALANCE = 500.0              # owner's demo balance (USD), for return / drawdown %

STALE_S = 5
SPREAD_FILTER_MULT = 3.0
MEDIAN_WINDOW_S = 3600
MEDIAN_MIN_SAMPLES = 300
STOP_SPREADS = 5.0
COOLDOWN_S = 5
MAX_WAIT_S = 60
PNL_RES = 0.001                    # USD resolution of the exact median histograms
RATIO_RES = 0.001                  # spread-units resolution of the median histograms

MODES = ("momentum", "fade")
LOOKBACKS = (2, 5, 10)
KS = (1, 2, 3)
RANDOM_HOLDS = (1.0, 5.0, 30.0, 60.0)
FEAS_H = (1, 5, 30, 60)
DEFAULT = ("momentum", 5, 2)

REPORT = ROOT / "reports" / "study_1s_trades.txt"
CSV = ROOT / "reports" / "study_1s_trades.csv"
RESULTS_MARKER = "=== RESULTS"


@dataclass(frozen=True)
class Run:
    name: str
    kind: str                # "signal" | "random"
    mode: str | None
    lookback_s: int | None
    k: float | None
    hold_s: float
    latency_ms: int
    spread_mult: float
    role: str                # trial-log role: explore | stress
    group: str               # grid | baseline | stress


def build_runs() -> list[Run]:
    runs = []
    for mode in MODES:
        for lb in LOOKBACKS:
            for k in KS:
                runs.append(Run(f"{mode}_L{lb}_k{k}", "signal", mode, lb, k, 1.0, 250, 1.0,
                                "explore", "grid"))
    for h in RANDOM_HOLDS:
        runs.append(Run(f"random_hold{h:g}s", "random", None, None, None, h, 250, 1.0,
                        "explore", "baseline"))
    m, lb, k = DEFAULT
    for tag, lat, sm in (("spread1.5", 250, 1.5), ("lat500", 500, 1.0),
                         ("spread1.5_lat500", 500, 1.5)):
        runs.append(Run(f"stress_{m}_L{lb}_k{k}_{tag}", "signal", m, lb, k, 1.0, lat, sm,
                        "stress", "stress"))
    return runs


# ---------------------------------------------------------------------------------- data
def month_path(symbol: str, ym: tuple[int, int]) -> Path:
    return TICK_DIR / symbol / f"{ym[0]:04d}-{ym[1]:02d}.parquet"


def prev_month(ym):
    y, m = ym
    return (y - 1, 12) if m == 1 else (y, m - 1)


def next_month(ym):
    y, m = ym
    return (y + 1, 1) if m == 12 else (y, m + 1)


def month_start_ns(ym) -> int:
    return int(pd.Timestamp(year=ym[0], month=ym[1], day=1, tz="UTC").value)


def file_ok(symbol: str, ym) -> bool:
    """Complete, readable cache file outside the holdout."""
    if tuple(ym) >= HOLDOUT_FIRST:
        return False
    p = month_path(symbol, ym)
    return p.exists() and (time.time() - p.stat().st_mtime) > MIN_FILE_AGE_S


def read_ticks(symbol: str, ym, lo_ns: int | None = None, hi_ns: int | None = None):
    """Ticks of one month file with lo <= ts < hi: (ts int64 ns, bid, ask), file order kept."""
    if tuple(ym) >= HOLDOUT_FIRST:
        raise RuntimeError(f"refusing to read holdout month {ym}")
    pf = pq.ParquetFile(month_path(symbol, ym))
    md, ti = pf.metadata, pf.schema_arrow.get_field_index("ts")
    groups = []
    for g in range(md.num_row_groups):
        st = md.row_group(g).column(ti).statistics
        if st is not None and st.has_min_max:
            gmin, gmax = pd.Timestamp(st.min).value, pd.Timestamp(st.max).value
            if (hi_ns is not None and gmin >= hi_ns) or (lo_ns is not None and gmax < lo_ns):
                continue
        groups.append(g)
    if not groups:
        return np.array([], np.int64), np.array([]), np.array([])
    tbl = pf.read_row_groups(groups, columns=["ts", "bid", "ask"])
    col = tbl.column("ts")
    factor = {"s": NS, "ms": 1_000_000, "us": 1_000, "ns": 1}[col.type.unit]
    ts = col.cast(pa.int64()).to_numpy().astype(np.int64) * factor
    bid = tbl.column("bid").to_numpy().astype(np.float64)
    ask = tbl.column("ask").to_numpy().astype(np.float64)
    if len(ts) > 1 and (np.diff(ts) < 0).any():
        o = np.argsort(ts, kind="stable")
        ts, bid, ask = ts[o], bid[o], ask[o]
    keep = np.ones(len(ts), bool)
    if lo_ns is not None:
        keep &= ts >= lo_ns
    if hi_ns is not None:
        keep &= ts < hi_ns
    return ts[keep], bid[keep], ask[keep]


def load_month_with_context(symbol: str, ym):
    """Month ticks plus the previous month's last ~hour (median / lookback warm-up) and the
    next month's first 3 minutes (exits near the month end), never from the holdout."""
    m0, m1 = month_start_ns(ym), month_start_ns(next_month(ym))
    parts = []
    if file_ok(symbol, prev_month(ym)):
        parts.append(read_ticks(symbol, prev_month(ym), lo_ns=m0 - (MEDIAN_WINDOW_S + 120) * NS,
                                hi_ns=m0))
    parts.append(read_ticks(symbol, ym, lo_ns=m0, hi_ns=m1))
    if file_ok(symbol, next_month(ym)):
        parts.append(read_ticks(symbol, next_month(ym), lo_ns=m1, hi_ns=m1 + 180 * NS))
    ts, bid, ask = (np.concatenate([p[i] for p in parts]) for i in range(3))
    if len(ts) > 1 and (np.diff(ts) < 0).any():
        raise RuntimeError(f"{symbol} {ym}: ticks out of order across month files")
    return ts, bid, ask, m0, m1


# ------------------------------------------------------------------------------ simulator
def walk_chain(nl: list, start: int) -> np.ndarray:
    n, out, i = len(nl), [], start
    append = out.append
    while i < n:
        append(i)
        i = nl[i]
    return np.asarray(out, dtype=np.int64)


def stop_scan(bid, ask, e, x, side, stop_px):
    """First tick in (e, x] crossing the stop (long: bid <= stop, short: ask >= stop).
    Returns (exit index, stopped flag); exit index = x when no crossing."""
    res, stopped = x.copy(), np.zeros(len(e), bool)
    active = np.arange(len(e))
    off = 1
    while active.size:
        j = e[active] + off
        alive = j <= x[active]
        active, j = active[alive], j[alive]
        if not active.size:
            break
        s = side[active]
        hit = np.where(s > 0, bid[j] <= stop_px[active], ask[j] >= stop_px[active])
        h = active[hit]
        res[h], stopped[h] = j[hit], True
        active = active[~hit]
        off += 1
    return res, stopped


def entry_exit_index(ts, t_ns, hold_s, latency_ms):
    """Entry = first tick >= t + latency; time exit = first tick >= entry_ts + hold + latency."""
    n = len(ts)
    lat = int(latency_ms) * 1_000_000
    e = np.searchsorted(ts, t_ns + lat, "left")
    x = np.searchsorted(ts, ts[np.minimum(e, n - 1)] + int(round(hold_s * NS)) + lat, "left")
    return e, x


def simulate(ts, bid, ask, cand_t, side, hold_s, latency_ms, start_after_ns, e=None, x=None):
    """Sequential one-position simulation over candidate decision times (sorted, ns).
    e / x: precomputed entry_exit_index() for cand_t (optional).
    Returns dict of per-trade arrays for the trades actually taken, plus drop counts."""
    n = len(ts)
    if e is None or x is None:
        e, x = entry_exit_index(ts, cand_t, hold_s, latency_ms)
    e, x = e.astype(np.int64), x.astype(np.int64)
    has_e = e < n
    e_c = np.minimum(e, n - 1)
    ok = has_e & ((ts[e_c] - cand_t) <= MAX_WAIT_S * NS)
    expired = int((~ok).sum())
    no_exit = int((ok & (x >= n)).sum())
    ok &= x < n
    keep = np.flatnonzero(ok)
    cand_t, side, e, x = cand_t[keep], side[keep], e[keep], x[keep]
    entry_px = np.where(side > 0, ask[e], bid[e])
    spread_e = ask[e] - bid[e]
    stop_px = entry_px - side * STOP_SPREADS * spread_e
    exit_idx, stopped = x.copy(), np.zeros(len(e), bool)
    known = np.zeros(len(e), bool)
    exit_ts = ts[x].copy()                       # provisional (time exit) = upper bound
    start = int(np.searchsorted(cand_t, start_after_ns, "left"))
    # Fixed point: walk the chain with the time exits (upper bounds), compute the true (stop)
    # exits of the visited trades, update their next pointers, walk again until every visited
    # trade's exit is known. The final walk only reads true exits, so it is the true chain.
    nl = np.searchsorted(cand_t, exit_ts + COOLDOWN_S * NS, "left").tolist()
    while True:
        chain = walk_chain(nl, start)
        need = chain[~known[chain]] if chain.size else chain
        if not need.size:
            break
        idx, st = stop_scan(bid, ask, e[need], x[need], side[need], stop_px[need])
        exit_idx[need], stopped[need], known[need] = idx, st, True
        exit_ts[need] = ts[idx]
        moved = need[st]                                   # only stopped trades exit earlier
        if moved.size:
            new = np.searchsorted(cand_t, exit_ts[moved] + COOLDOWN_S * NS, "left")
            for i, v in zip(moved.tolist(), new.tolist()):
                nl[i] = v
    c = chain
    xi = exit_idx[c]
    sd = side[c]
    exit_px = np.where(sd > 0, bid[xi], ask[xi])
    mid_e = 0.5 * (bid[e[c]] + ask[e[c]])
    mid_x = 0.5 * (bid[xi] + ask[xi])
    return {
        "t": cand_t[c], "side": sd, "pnl": (exit_px - entry_px[c]) * sd,
        "spread": spread_e[c], "stopped": stopped[c], "gross": (mid_x - mid_e) * sd,
        "absmove": np.abs(mid_x - mid_e), "exit_ts": ts[xi],
        "expired": expired, "no_exit": no_exit, "candidates": int(len(keep) + expired + no_exit),
    }


def value_counts(v: np.ndarray, res: float):
    q = np.round(v / res).astype(np.int64)
    u, cnt = np.unique(q, return_counts=True)
    return u, cnt


def summarize_trades(tr: dict, usd: float, td_of_t) -> dict:
    pnl = tr["pnl"] * usd
    spr = tr["spread"] * usd
    n = len(pnl)
    out = {"n": n, "expired": tr["expired"], "no_exit": tr["no_exit"],
           "candidates": tr["candidates"]}
    if n == 0:
        out.update({k: 0.0 for k in ("sum", "sumsq", "wins", "sum_spread", "stopped", "sum_ratio",
                                     "sumsq_ratio", "gross_win", "gross_loss", "sum_gross",
                                     "sum_absmove")})
        out.update({"med_pnl": (np.array([], np.int64), np.array([], np.int64)),
                    "med_ratio": (np.array([], np.int64), np.array([], np.int64)),
                    "daily": (np.array([], np.int64), np.array([])),
                    "eq": (0.0, 0.0, 0.0, 0.0)})
        return out
    ratio = np.where(spr > 0, pnl / np.where(spr > 0, spr, 1.0), 0.0)
    cs = np.concatenate([[0.0], np.cumsum(pnl)])
    peak = np.maximum.accumulate(cs)
    td = td_of_t(tr["t"])
    tdu, inv = np.unique(td, return_inverse=True)
    out.update({
        "sum": float(pnl.sum()), "sumsq": float((pnl ** 2).sum()), "wins": int((pnl > 0).sum()),
        "sum_spread": float(spr.sum()), "stopped": int(tr["stopped"].sum()),
        "sum_ratio": float(ratio.sum()), "sumsq_ratio": float((ratio ** 2).sum()),
        "gross_win": float(pnl[pnl > 0].sum()), "gross_loss": float(-pnl[pnl < 0].sum()),
        "sum_gross": float((tr["gross"] * usd).sum()),
        "sum_absmove": float((tr["absmove"] * usd).sum()),
        "med_pnl": value_counts(pnl, PNL_RES), "med_ratio": value_counts(ratio, RATIO_RES),
        "daily": (tdu, np.bincount(inv, weights=pnl)),
        "eq": (float(cs[-1]), float(cs.max()), float(cs.min()), float((peak - cs).max())),
    })
    return out


def build_grid(ts, bid, ask, m0: int, m1: int) -> dict:
    """Decision-time state for every whole second t in [m0, m1) (see module docstring)."""
    s0, nd = m0 // NS - MEDIAN_WINDOW_S, (m1 - m0) // NS
    S = np.arange(s0, m1 // NS + max(FEAS_H) + 1, dtype=np.int64)       # 1-s sample grid
    tS = S * NS
    i0 = np.searchsorted(ts, tS, "right") - 1
    has = i0 >= 0
    i0c = np.maximum(i0, 0)
    fresh = has & (ts[i0c] > tS - STALE_S * NS)
    spr_all = np.where(has, ask[i0c] - bid[i0c], np.nan)
    mid_all = np.where(has, 0.5 * (ask[i0c] + bid[i0c]), np.nan)
    del i0, i0c, has
    med_prev = (pd.Series(np.where(fresh, spr_all, np.nan))
                .rolling(MEDIAN_WINDOW_S, min_periods=MEDIAN_MIN_SAMPLES).median()
                .shift(1).to_numpy())
    D = np.arange(MEDIAN_WINDOW_S, MEDIAN_WINDOW_S + nd)             # decision seconds in S
    sD, tD = S[D], tS[D]
    spr, mid, med = spr_all[D], mid_all[D], med_prev[D]

    # New York clock (offset per UTC hour is exact: DST switches on whole hours)
    h0, h1 = sD[0] // 3600, sD[-1] // 3600
    H = np.arange(h0, h1 + 1, dtype=np.int64)
    off = (pd.DatetimeIndex(H * 3600 * NS, tz="UTC").tz_convert("America/New_York")
           .tz_localize(None).asi8 // NS) - H * 3600
    local = sD + off[sD // 3600 - h0]
    sod, wd = local % 86400, (local // 86400 + 3) % 7                  # Mon = 0
    blocked = (((sod >= 16 * 3600 + 45 * 60) & (sod < 17 * 3600 + 10 * 60))
               | ((wd == 4) & (sod >= 16 * 3600 + 30 * 60)) | (wd == 5)
               | ((wd == 6) & (sod < 17 * 3600 + 10 * 60)))
    td_D = (local + 7 * 3600) // 86400                                 # trading-day number
    base = fresh[D] & ~blocked
    with np.errstate(invalid="ignore"):
        spread_ok = spr <= SPREAD_FILTER_MULT * med                       # NaN median -> False
    elig = base & spread_ok
    return {"nd": nd, "D": D, "sD": sD, "tD": tD, "spr": spr, "mid": mid, "mid_all": mid_all,
            "med": med, "base": base, "elig": elig, "td_D": td_D}


def process_month(args) -> dict:
    symbol, ym, runs, seed = args
    t_start = time.time()
    usd = USD_PER_UNIT[symbol]
    ts, bid, ask, m0, m1 = load_month_with_context(symbol, ym)
    n_ticks_month = int(((ts >= m0) & (ts < m1)).sum())
    g = build_grid(ts, bid, ask, m0, m1)
    nd, D, sD, tD, spr, mid, mid_all = (g[k] for k in ("nd", "D", "sD", "tD", "spr", "mid", "mid_all"))
    base, elig, td_D = g["base"], g["elig"], g["td_D"]
    del g

    def td_of_t(t_ns):
        return td_D[(t_ns // NS - sD[0]).astype(np.int64)]

    # feasibility: eligible trading-hours seconds, |mid(t+h) - mid(t)| vs spread(t)
    feas = {"secs": int(base.sum()), "secs_spread_ok": int(elig.sum()),
            "td": np.unique(td_D[base]), "sum_spread": float((spr[base] * usd).sum())}
    for h in FEAS_H:
        dm = np.abs(mid_all[D + h] - mid)[base]
        sb = spr[base]
        feas[f"gt1_{h}"] = int((dm > sb).sum())
        feas[f"gt2_{h}"] = int((dm > 2 * sb).sum())
        feas[f"absmove_{h}"] = float((dm * usd).sum())

    moves = {lb: mid - mid_all[D - lb] for lb in LOOKBACKS}
    rng = np.random.default_rng([seed, ym[0], ym[1]])
    rand_side = (rng.integers(0, 2, size=nd) * 2 - 1).astype(np.int8)

    results = {}
    widened = {}
    ex_cache: dict = {}                       # (latency, hold) -> entry/exit index per second
    for run in runs:
        key = (run.latency_ms, run.hold_s)
        if key not in ex_cache:
            e_all, x_all = entry_exit_index(ts, tD, run.hold_s, run.latency_ms)
            ex_cache[key] = (e_all.astype(np.int32), x_all.astype(np.int32))
        e_all, x_all = ex_cache[key]
        sm = run.spread_mult
        if sm != 1.0 and sm not in widened:
            mid_t, half = 0.5 * (bid + ask), 0.5 * (ask - bid) * sm
            widened[sm] = (mid_t - half, mid_t + half)
        b, a = widened.get(sm, (bid, ask))
        if run.kind == "random":
            mask = elig
            side = rand_side[mask]
        else:
            mv = moves[run.lookback_s]
            with np.errstate(invalid="ignore"):
                mask = elig & (np.abs(mv) >= run.k * spr * sm) & (mv != 0)
            side = np.sign(mv[mask]).astype(np.int8)
            if run.mode == "fade":
                side = -side
        tr = simulate(ts, b, a, tD[mask], side.astype(np.int64), run.hold_s, run.latency_ms, m0,
                      e=e_all[mask], x=x_all[mask])
        results[run.name] = summarize_trades(tr, usd, td_of_t)
    return {"symbol": symbol, "ym": ym, "year": ym[0], "ticks": n_ticks_month, "feas": feas,
            "runs": results, "secs": round(time.time() - t_start, 1)}


# ---------------------------------------------------------------------------- aggregation
class Acc:
    SUMS = ("n", "sum", "sumsq", "wins", "sum_spread", "stopped", "sum_ratio", "sumsq_ratio",
            "gross_win", "gross_loss", "sum_gross", "sum_absmove", "expired", "no_exit",
            "candidates")

    def __init__(self):
        self.s = {k: 0.0 for k in self.SUMS}
        self.med_pnl, self.med_ratio = [], []
        self.daily: dict[int, float] = {}
        self.cum = self.peak = self.maxdd = 0.0
        self.days: set[int] = set()

    def add(self, r: dict, days):
        for k in self.SUMS:
            self.s[k] += r[k]
        self.med_pnl.append(r["med_pnl"])
        self.med_ratio.append(r["med_ratio"])
        for d, v in zip(r["daily"][0].tolist(), r["daily"][1].tolist()):
            self.daily[d] = self.daily.get(d, 0.0) + v
        self.days.update(days.tolist())
        S, mx, mn, dd = r["eq"]                       # months arrive in chronological order
        self.maxdd = max(self.maxdd, dd, self.peak - (self.cum + mn))
        self.peak = max(self.peak, self.cum + mx)
        self.cum += S

    @staticmethod
    def _median(parts, res):
        parts = [p for p in parts if len(p[0])]
        if not parts:
            return float("nan")
        v = np.concatenate([p[0] for p in parts])
        c = np.concatenate([p[1] for p in parts])
        u, inv = np.unique(v, return_inverse=True)
        w = np.bincount(inv, weights=c)
        cw = np.cumsum(w)
        tot = cw[-1]
        lo = u[np.searchsorted(cw, tot / 2.0, "left")]
        hi = u[np.searchsorted(cw, tot / 2.0 + 1e-9, "right")] if tot % 2 == 0 else lo
        return 0.5 * (lo + hi) * res

    def metrics(self) -> dict:
        s, n = self.s, int(self.s["n"])
        days = max(len(self.days), 1)
        out = {"trades": n, "trading_days": len(self.days), "trades_per_day": n / days,
               "expired": int(s["expired"]), "no_exit": int(s["no_exit"]),
               "candidates": int(s["candidates"])}
        if n == 0:
            return out
        mean = s["sum"] / n
        var = max((s["sumsq"] - n * mean ** 2) / max(n - 1, 1), 0.0)
        mr = s["sum_ratio"] / n
        var_r = max((s["sumsq_ratio"] - n * mr ** 2) / max(n - 1, 1), 0.0)
        d = np.array([self.daily.get(k, 0.0) for k in sorted(self.days)]) if self.days else np.array([])
        sharpe_d = (float(d.mean() / d.std(ddof=1) * math.sqrt(252))
                    if len(d) > 1 and d.std(ddof=1) > 0 else float("nan"))
        out.update({
            "mean_usd": mean, "median_usd": self._median(self.med_pnl, PNL_RES),
            "std_usd": math.sqrt(var), "t_stat": mean / math.sqrt(var / n) if var > 0 else float("nan"),
            "mean_spreads": mr, "median_spreads": self._median(self.med_ratio, RATIO_RES),
            "win_rate": s["wins"] / n, "total_usd": s["sum"], "mean_spread_usd": s["sum_spread"] / n,
            "stopped_frac": s["stopped"] / n,
            "profit_factor": s["gross_win"] / s["gross_loss"] if s["gross_loss"] > 0 else float("nan"),
            "mean_gross_usd": s["sum_gross"] / n, "mean_absmove_usd": s["sum_absmove"] / n,
            "max_dd_usd": self.maxdd, "sharpe_daily_ann": sharpe_d,
            "avg_r": mr / STOP_SPREADS,
            "sharpe_r": mr / math.sqrt(var_r) if var_r > 0 else float("nan"),
        })
        return out


# ------------------------------------------------------------------------------- trial log
def log_runs(runs, aggs, symbol, months, dry: bool) -> tuple[int, int]:
    existing = load_trials(DEFAULT_TRIAL_LOG)
    start = pd.Timestamp(month_start_ns(months[0]), tz="UTC").isoformat()
    end = pd.Timestamp(month_start_ns(next_month(months[-1])), tz="UTC").isoformat()
    added = skipped = 0
    for run in runs:
        m = aggs[run.name]["all"].metrics()
        desc = {"name": "scalp_1s_random" if run.kind == "random" else "scalp_1s",
                "mode": run.mode, "lookback_s": run.lookback_s, "k": run.k,
                "hold_s": run.hold_s, "symbols": [symbol], "decision_every_s": 1,
                "stop_spreads": STOP_SPREADS, "cooldown_s": COOLDOWN_S,
                "spread_filter_mult": SPREAD_FILTER_MULT, "stale_s": STALE_S}
        overrides = {"latency_ms": run.latency_ms, "spread_mult": run.spread_mult,
                     "months": [f"{y:04d}-{mm:02d}" for y, mm in months],
                     "lot": 0.01, "start_balance_usd": START_BALANCE,
                     "metric_basis": "fixed 0.01 lot; return_pct and max_dd_mtm_pct = closed-trade "
                                     "USD / 500 start balance; avg_r = P&L / (5 x entry spread)",
                     "study": "scripts/study_1s_trades.py"}
        metrics = {
            "trades": m["trades"],
            "return_pct": 100 * m.get("total_usd", 0.0) / START_BALANCE,
            "profit_factor": m.get("profit_factor"),
            "max_dd_mtm_pct": 100 * m.get("max_dd_usd", 0.0) / START_BALANCE,
            "sharpe_daily_ann": m.get("sharpe_daily_ann"),
            "avg_r": m.get("avg_r"), "sharpe_r": m.get("sharpe_r"),
        }
        norm = json.loads(json.dumps({"s": desc, "o": overrides}))
        dup = any(t.get("strategy") == norm["s"] and t.get("settings_overrides") == norm["o"]
                  and t.get("role") == run.role
                  and t.get("period") == {"start": start, "end": end}
                  and t.get("symbols") == [symbol] for t in existing)
        if dup:
            skipped += 1
            continue
        if not dry:
            log_trial(desc, [symbol], start, end, run.role, metrics, settings_overrides=overrides)
        added += 1
    return added, skipped


# --------------------------------------------------------------------------------- report
def fmt(v, nd=3):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "nan"
    return f"{v:.{nd}f}"


def run_table(rows: list[tuple[str, dict]]) -> list[str]:
    hdr = (f"{'run':<40}{'trades':>9}{'/day':>8}{'mean$':>9}{'med$':>8}{'meanSp':>8}{'medSp':>7}"
           f"{'t':>8}{'win%':>7}{'total$':>11}{'spread$':>8}{'stop%':>7}{'gross$':>8}{'PF':>6}")
    out = [hdr, "-" * len(hdr)]
    for name, m in rows:
        if not m.get("trades"):
            out.append(f"{name:<40}{0:>9}")
            continue
        out.append(
            f"{name:<40}{m['trades']:>9}{m['trades_per_day']:>8.1f}{m['mean_usd']:>9.4f}"
            f"{m['median_usd']:>8.3f}{m['mean_spreads']:>8.3f}{m['median_spreads']:>7.2f}"
            f"{m['t_stat']:>8.1f}{100 * m['win_rate']:>7.1f}{m['total_usd']:>11.1f}"
            f"{m['mean_spread_usd']:>8.3f}{100 * m['stopped_frac']:>7.2f}"
            f"{m['mean_gross_usd']:>8.4f}{fmt(m['profit_factor'], 2):>6}")
    return out


def year_table(aggs_run: dict) -> list[str]:
    hdr = (f"  {'year':<6}{'trades':>9}{'/day':>8}{'mean$':>9}{'meanSp':>8}{'t':>8}{'win%':>7}"
           f"{'total$':>11}{'spread$':>8}{'stop%':>7}")
    out = [hdr]
    for key in sorted(k for k in aggs_run if k != "all") + ["all"]:
        m = aggs_run[key].metrics()
        if not m.get("trades"):
            out.append(f"  {key!s:<6}{0:>9}")
            continue
        out.append(f"  {key!s:<6}{m['trades']:>9}{m['trades_per_day']:>8.1f}{m['mean_usd']:>9.4f}"
                   f"{m['mean_spreads']:>8.3f}{m['t_stat']:>8.1f}{100 * m['win_rate']:>7.1f}"
                   f"{m['total_usd']:>11.1f}{m['mean_spread_usd']:>8.3f}"
                   f"{100 * m['stopped_frac']:>7.2f}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbols", nargs="+", default=["XAUUSDm"])
    ap.add_argument("--every", type=int, default=1, help="use every Nth dev month")
    ap.add_argument("--months", nargs="*", help="explicit YYYY-MM list (dev period only)")
    ap.add_argument("--workers", type=int, default=1, help="parallel months (each needs up to ~1.7 GB RAM)")
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--no-log", action="store_true", help="do not append to reports/trials.jsonl")
    ap.add_argument("--no-report", action="store_true", help="print only, keep report/CSV files")
    args = ap.parse_args(argv)

    runs = build_runs()
    t0 = time.time()
    all_lines, csv_rows = [], []
    for symbol in args.symbols:
        if args.months:
            wanted = [tuple(int(p) for p in s.split("-")) for s in args.months]
        else:
            wanted, ym = [], DEV_FIRST
            while ym <= DEV_LAST:
                wanted.append(ym)
                ym = next_month(ym)
            wanted = wanted[::max(1, args.every)]
        bad = [ym for ym in wanted if not (DEV_FIRST <= ym <= DEV_LAST)]
        if bad:
            raise SystemExit(f"months outside the dev period 2021-01..2026-04: {bad}")
        months = [ym for ym in wanted if file_ok(symbol, ym)]
        missing = [ym for ym in wanted if ym not in months]
        if not months:
            print(f"{symbol}: no complete dev months found, skipped", flush=True)
            continue
        print(f"{symbol}: {len(months)} months, {len(runs)} runs, workers={args.workers}", flush=True)
        aggs = {r.name: {"all": Acc()} for r in runs}
        feas_tot: dict = {}
        feas_days: set = set()
        ticks_tot = 0
        jobs = [(symbol, ym, runs, args.seed) for ym in months]
        if args.workers > 1:
            ex = ProcessPoolExecutor(max_workers=args.workers)
            it = ex.map(process_month, jobs)
        else:
            ex, it = None, map(process_month, jobs)
        for res in it:                                # map keeps chronological order
            ym, yr = res["ym"], res["year"]
            ticks_tot += res["ticks"]
            f = res["feas"]
            feas_days.update(f["td"].tolist())
            for k, v in f.items():
                if k != "td":
                    feas_tot[k] = feas_tot.get(k, 0) + v
            for r in runs:
                rr = res["runs"][r.name]
                aggs[r.name].setdefault(yr, Acc()).add(rr, f["td"])
                aggs[r.name]["all"].add(rr, f["td"])
            d = res["runs"][f"{DEFAULT[0]}_L{DEFAULT[1]}_k{DEFAULT[2]}"]
            print(f"  {ym[0]}-{ym[1]:02d} ticks={res['ticks']:>9} {res['secs']:>5}s  default: "
                  f"n={d['n']} sum=${d['sum']:.1f}   [{time.time() - t0:.0f}s]", flush=True)
        if ex is not None:
            ex.shutdown()

        # ------------------------------------------------------------------ report body
        L = []
        mlist = ", ".join(f"{y}-{m:02d}" for y, m in months)
        L += [f"--- {symbol} ---",
              f"Months used ({len(months)}): {mlist}",
              f"Skipped (missing or still being written): "
              f"{', '.join(f'{y}-{m:02d}' for y, m in missing) or 'none'}",
              f"Ticks: {ticks_tot:,}   trading days with eligible seconds: {len(feas_days)}",
              ""]
        secs = feas_tot["secs"]
        L += ["Feasibility (eligible trading-hours seconds, stale/rollover/weekend filters, no spread filter):",
              f"  eligible seconds: {secs:,}  ({100 * feas_tot['secs_spread_ok'] / max(secs, 1):.2f}% also pass "
              f"the 3x-median spread filter); mean spread {feas_tot['sum_spread'] / max(secs, 1):.4f} USD per 0.01 lot",
              f"  {'window':<8}{'|dmid|>spread':>15}{'|dmid|>2*spread':>17}{'mean|dmid| $':>14}{'mean|dmid|/mean spread':>24}"]
        for h in FEAS_H:
            am = feas_tot[f"absmove_{h}"] / max(secs, 1)
            L.append(f"  {str(h) + 's':<8}{100 * feas_tot[f'gt1_{h}'] / max(secs, 1):>14.2f}%"
                     f"{100 * feas_tot[f'gt2_{h}'] / max(secs, 1):>16.2f}%{am:>14.4f}"
                     f"{am / (feas_tot['sum_spread'] / max(secs, 1)):>24.3f}")
        L.append("")
        L += ["Column key: trades; /day = trades per trading day; mean$/med$ = mean/median P&L per trade in "
              "USD per 0.01 lot;",
              "  meanSp/medSp = P&L per trade in units of the entry spread; t = t-stat of the mean; win% = P&L>0;",
              "  total$ = sum over the sample per 0.01 lot; spread$ = mean entry spread (USD per 0.01 lot);",
              "  stop% = trades closed by the 5x-spread stop; gross$ = mean mid-to-mid P&L (before spread); PF = profit factor.",
              ""]
        for group, title in (("grid", "Grid (hold 1 s, latency 250 ms)"),
                             ("baseline", "Random-side baseline (latency 250 ms)"),
                             ("stress", f"Cost stress, default config {DEFAULT}")):
            rows = [(r.name, aggs[r.name]["all"].metrics()) for r in runs if r.group == group]
            if group == "stress":
                dn = f"{DEFAULT[0]}_L{DEFAULT[1]}_k{DEFAULT[2]}"
                rows = [(dn + " (base)", aggs[dn]["all"].metrics())] + rows
            L += [title] + run_table(rows) + [""]
            if group == "baseline":
                L.append("  Cost vs movement (random side): spread paid vs mean |mid move| from entry to exit tick")
                L.append(f"  {'hold':<8}{'spread$':>9}{'|dmid|$':>9}{'spread/|dmid|':>15}{'net mean$':>11}"
                         f"{'net in spreads':>16}{'stop%':>7}")
                for name, m in rows:
                    if m.get("trades"):
                        L.append(f"  {name.replace('random_hold', ''):<8}{m['mean_spread_usd']:>9.4f}"
                                 f"{m['mean_absmove_usd']:>9.4f}"
                                 f"{m['mean_spread_usd'] / max(m['mean_absmove_usd'], 1e-12):>15.2f}"
                                 f"{m['mean_usd']:>11.4f}{m['mean_spreads']:>16.3f}"
                                 f"{100 * m['stopped_frac']:>7.2f}")
                L.append("")

        grid = [r for r in runs if r.group == "grid"]
        dm = aggs[f"{DEFAULT[0]}_L{DEFAULT[1]}_k{DEFAULT[2]}"]["all"].metrics()
        if dm.get("trades"):
            per_day = dm["total_usd"] / max(dm["trading_days"], 1)
            L += [f"Default config at 0.01 lot: {per_day:.2f} USD per trading day "
                  f"({dm['trades_per_day']:.0f} trades/day); a {START_BALANCE:.0f} USD balance would last about "
                  f"{START_BALANCE / -per_day:.1f} trading days" if per_day < 0 else
                  f"Default config at 0.01 lot: +{per_day:.2f} USD per trading day",
                  f"  max drawdown {dm['max_dd_usd']:.1f} USD per 0.01 lot; signals dropped: "
                  f"{dm['expired']} expired (no tick within {MAX_WAIT_S} s), {dm['no_exit']} without exit tick",
                  ""]
        elig_g = [(r, aggs[r.name]["all"].metrics()) for r in grid]
        elig_g = [(r, m) for r, m in elig_g if m.get("trades", 0) >= 300]
        best = max(elig_g, key=lambda rm: (rm[1]["mean_usd"], rm[1]["total_usd"]))[0] if elig_g else None
        dname = f"{DEFAULT[0]}_L{DEFAULT[1]}_k{DEFAULT[2]}"
        L += [f"Per-year: default {dname}"] + year_table(aggs[dname]) + [""]
        if best is not None:
            L += [f"Per-year: best grid point by the pre-registered rule = {best.name}"] + year_table(aggs[best.name]) + [""]
        L += ["Per-year: random_hold1s (pure cost of a 1-second round trip)"] + year_table(aggs["random_hold1s"]) + [""]

        verdicts = []
        for r in grid:
            per_year = [aggs[r.name][y].metrics() for y in aggs[r.name] if y != "all"]
            m = aggs[r.name]["all"].metrics()
            pos_years = sum(1 for py in per_year if py.get("trades") and py["mean_usd"] > 0)
            earns = m.get("trades", 0) >= 300 and m["mean_usd"] > 0 and m["t_stat"] >= 2 and pos_years >= 4
            verdicts.append((r.name, earns, pos_years, len(per_year)))
        n_earn = sum(v[1] for v in verdicts)
        L += [f"Pre-registered verdict: {n_earn} of {len(grid)} grid points 'earn' "
              f"(mean > 0, t >= 2, positive in >= 4 calendar years)."]
        L += ["  positive years per grid point: " + ", ".join(f"{n}={p}/{t}" for n, _, p, t in verdicts), ""]
        all_lines += L

        for r in runs:
            for key, acc in aggs[r.name].items():
                m = acc.metrics()
                csv_rows.append({"symbol": symbol, "run": r.name, "group": r.group, "period": str(key),
                                 **{k: v for k, v in asdict(r).items() if k not in ("name", "group")}, **m})

        if not args.no_log:
            added, skipped = log_runs(runs, aggs, symbol, months, dry=False)
            all_lines.append(f"Trial log ({DEFAULT_TRIAL_LOG.name}): {added} runs appended, "
                             f"{skipped} identical records already present (not duplicated).")
            all_lines.append("")

    elapsed = time.time() - t0
    caveats = [
        "Caveats:",
        "- Exness's archive is indicative QUOTES (throttled, no executions). Fills here are quote-exact,",
        "  not fill-exact: real demo fills can be worse (requotes, slippage, MT5 order round-trip time,",
        "  the 250 ms latency may be optimistic for a bot that polls once a second).",
        "- Spread filter, k*spread threshold and stop all use the archive spread; the live demo spread can differ.",
        "- t-stats treat trades as independent; overlapping market regimes make them optimistic.",
        "- Best-of-18 is selected in-sample: its numbers are biased upward (selection bias).",
        "- Month boundaries: each month's simulation starts flat (an open trade from the previous month is",
        "  ignored), at most one trade per month per run is affected.",
    ]
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    body = [f"{RESULTS_MARKER} (generated {now} by scripts/study_1s_trades.py, {elapsed:.0f}s) ===", ""] \
        + all_lines + caveats
    text = "\n".join(body)
    print(text)
    if args.no_report:
        return
    head = REPORT.read_text(encoding="utf-8") if REPORT.exists() else ""
    head = head.split("\n" + RESULTS_MARKER)[0].rstrip() if head else \
        "(pre-registration block missing: it was expected at the top of this file)"
    REPORT.write_text(head + "\n\n" + text + "\n", encoding="utf-8")
    if csv_rows:
        pd.DataFrame(csv_rows).to_csv(CSV, index=False)
    print(f"\nwrote {REPORT} and {CSV}")


if __name__ == "__main__":
    main()
