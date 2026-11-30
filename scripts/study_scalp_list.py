"""The owner's list of five scalping strategies (2026-11-30), tested on recorded Exness gold ticks.

Rules, parameters and the decision rule are in PREREG below and were written to the report file before any
result was computed. Dev period only (2021-01 .. 2026-04); the final holdout (2026-05 ..) is never read.
Gold, 0.01 lot = 1 oz, so a price difference in USD is the P&L in USD.

    .venv/Scripts/python.exe scripts/study_scalp_list.py
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEV_FIRST, DEV_LAST = (2021, 1), (2026, 4)
SELECT_UNTIL = (2024, 12)
OUT = ROOT / "reports" / "study_scalp_list.txt"
VARIANTS = ["tick_scalp", "vwap_fade", "vwap_fade_wide", "micro_breakout"]
STALE_S, COOLDOWN_S = 5, 5

PREREG = """OWNER'S SCALPING LIST ON GOLD (XAUUSDm, Exness Standard) -- PRE-REGISTRATION
Written {now} UTC, BEFORE any result of this study was computed.

Not testable / not possible here:
- Market making: a retail account cannot post quotes inside Exness's spread; only the broker earns it.
- Order-flow momentum: needs the trade tape. Exness gives bid and ask only, no trades, no volume.

Tested (number of quote updates stands in for "volume", mid-price average (TWAP) for VWAP):
Common: 1-second grid of the last bid/ask; a second is stale if no tick came for {stale} s. Decisions use data up to the
end of second t. Entry at the quote of second t+1 (ask for buys, bid for sells). The take-profit is a broker order: filled
exactly at its price (generous). The stop is filled at the quote of the second that crosses it. If both are crossed in
one second the stop counts. Time exit at that second's quote. One position at a time, {cool} s pause. Skipped: stale seconds,
windows with more than 20 % stale seconds, spread > 3 x the previous hour's median, 20:30-23:30 UTC, weekends.
- tick_scalp: updates in the last 5 s >= 3 x the 300 s average; direction of the last 5 s; target 1 spread net,
  stop when the price is 1 spread against us (a loss of 2 spreads with the cost), at most 10 s. (A target of 1-3 ticks is smaller than the spread and cannot win.)
- vwap_fade: |mid - TWAP(300 s)| >= 2 sigma(300 s), 00:00-06:00 UTC only (quiet session); target: mid back at the TWAP;
  stop: the same distance further away; at most 300 s.
- vwap_fade_wide: the same, only if the distance is also >= 3 x spread.
- micro_breakout: range of the previous 10 s <= 1 spread, mid leaves it, updates in this second >= 2 x the 60 s average,
  07:00-20:00 UTC; target 2 spreads net, stop as in tick_scalp, at most 30 s.

Decision rule: choose the variant with the best average net P&L per trade in 2021-2024 (at least 500 trades). It counts as
working only if its average net P&L is > 0 in 2021-2024 AND in 2025-01..2026-04, each with a day-clustered t > 2.
No parameter is changed after seeing results.
"""


def months():
    y, m = DEV_FIRST
    while (y, m) <= DEV_LAST:
        yield (y, m)
        y, m = (y, m + 1) if m < 12 else (y + 1, 1)


def roll_sum(x: np.ndarray, n: int) -> np.ndarray:
    """Sum of the last n values including the current one; the first n-1 are NaN."""
    c = np.cumsum(np.concatenate([[0.0], x]))
    out = np.full(len(x), np.nan)
    out[n - 1:] = c[n:] - c[:-n]
    return out


def make_grid(ts_ms: np.ndarray, bid: np.ndarray, ask: np.ndarray) -> dict:
    sec = ts_ms // 1000
    s0, n = int(sec[0]), int(sec[-1] - sec[0]) + 1
    k = (sec - s0).astype(np.int64)
    last = np.full(n, -1, np.int64)
    last[k] = np.arange(len(k))                       # the last tick of each second
    has = last >= 0
    idx = np.maximum.accumulate(np.where(has, np.arange(n), 0))
    g = {"t": s0 + np.arange(n), "bid": bid[last[idx]], "ask": ask[last[idx]],
         "n": np.bincount(k, minlength=n).astype(float), "stale": (np.arange(n) - idx) >= STALE_S}
    g["mid"] = (g["bid"] + g["ask"]) / 2
    g["spread"] = g["ask"] - g["bid"]
    return g


def allowed(g: dict) -> np.ndarray:
    t, n = g["t"], len(g["t"])
    sod, dow = t % 86400, (t // 86400 + 4) % 7       # 0 = Sunday
    ok = ~g["stale"] & ((sod < 73800) | (sod >= 84600)) & (dow != 6)
    ok &= ~((dow == 0) & (sod < 84600)) & (g["spread"] > 0)
    hour = t // 3600 - t[0] // 3600
    med = np.full(int(hour[-1]) + 1, np.nan)
    for h in range(len(med)):
        a, b = np.searchsorted(hour, [h, h + 1])
        x = g["spread"][a:b][~g["stale"][a:b]]
        if len(x) >= 300:
            med[h] = np.median(x)
    prev = np.concatenate([[np.nan], med[:-1]])[hour]
    with np.errstate(invalid="ignore"):
        return ok & (g["spread"] <= 3 * prev)


def candidates(g: dict, name: str, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """(seconds, side, target distance from the signal's mid, max hold). NaN target = in spreads, see simulate."""
    mid, spr, n, sod = g["mid"], g["spread"], g["n"], g["t"] % 86400
    size = len(mid)
    with np.errstate(invalid="ignore", divide="ignore"):
        if name == "tick_scalp":
            base = roll_sum(n, 300) / 60
            move = np.concatenate([np.zeros(5), mid[5:] - mid[:-5]])
            hit = (roll_sum(n, 5) >= 3 * base) & (move != 0) & (roll_sum(g["stale"], 300) <= 60)
            side, dist, hold = np.sign(move), np.full(size, np.nan), 10
        elif name in ("vwap_fade", "vwap_fade_wide"):
            x = mid - mid[0]                            # keeps the squares small
            mean = roll_sum(x, 300) / 300
            var = roll_sum(x * x, 300) / 300 - mean * mean
            dev = x - mean
            hit = (np.abs(dev) >= 2 * np.sqrt(np.maximum(var, 0))) & (var > 1e-8) & (sod < 21600)
            hit &= roll_sum(g["stale"], 300) <= 60
            if name == "vwap_fade_wide":
                hit &= np.abs(dev) >= 3 * spr
            side, dist, hold = -np.sign(dev), np.abs(dev), 300
        else:
            hi = np.full(size, np.nan)
            lo = np.full(size, np.nan)
            w = np.lib.stride_tricks.sliding_window_view(mid, 10)
            hi[10:], lo[10:] = w[:-1].max(axis=1), w[:-1].min(axis=1)     # the 10 seconds BEFORE t
            up, dn = mid > hi, mid < lo
            hit = (up | dn) & (hi - lo <= spr) & (n >= 2 * roll_sum(n, 60) / 60) & (roll_sum(g["stale"], 60) <= 12)
            hit &= (sod >= 25200) & (sod < 72000)
            side, dist, hold = np.where(up, 1.0, -1.0), np.full(size, np.nan), 30
        i = np.flatnonzero(hit & ok)
    return i, side[i], dist[i], hold


def simulate(g: dict, name: str, ok: np.ndarray) -> np.ndarray:
    """Rows: day, net, gross (mid to mid), seconds held."""
    idx, sides, dists, hold = candidates(g, name, ok)
    bid, ask, mid, spr, stale, size = g["bid"], g["ask"], g["mid"], g["spread"], g["stale"], len(g["mid"])
    free, rows = 0, []
    for i, side, dist in zip(idx, sides, dists):
        if i < free or i + 1 + hold >= size or stale[i + 1]:
            continue
        e = i + 1
        buy = side > 0
        entry, s = (ask[e] if buy else bid[e]), spr[e]
        out = (bid if buy else ask)[e + 1:e + 1 + hold]
        if np.isnan(dist):
            tp, sl = entry + side * (2 if name == "micro_breakout" else 1) * s, entry - side * 2 * s
            # the closing side starts 1 spread away from entry, so 2 spreads = 1 spread of movement
        else:
            aim = mid[i] + side * dist                 # where the average was at the signal
            tp, sl = aim - side * s / 2, mid[i] - side * dist - side * s / 2
        win = np.flatnonzero(out >= tp if buy else out <= tp)
        lose = np.flatnonzero(out <= sl if buy else out >= sl)
        w, l = (win[0] if len(win) else hold), (lose[0] if len(lose) else hold)
        if l <= w and l < hold:
            x, price = l, out[l]
        elif w < hold:
            x, price = w, tp
        else:
            x, price = hold - 1, out[hold - 1]
        rows.append((g["t"][i] // 86400, side * (price - entry), side * (mid[e + 1 + x] - mid[e]), x + 1))
        free = e + 1 + x + COOLDOWN_S
    return np.array(rows, dtype=float).reshape(-1, 4)


def run_month(ym):
    assert DEV_FIRST <= ym <= DEV_LAST, "holdout"
    t = pq.read_table(ROOT / "data" / "ticks" / "XAUUSDm" / f"{ym[0]}-{ym[1]:02d}.parquet", columns=["ts", "bid", "ask"])
    ts = t["ts"].to_numpy().astype("datetime64[ms]").astype(np.int64)
    g = make_grid(ts, t["bid"].to_numpy(), t["ask"].to_numpy())
    ok = allowed(g)
    return ym, {v: simulate(g, v, ok) for v in VARIANTS}


def stats(r: np.ndarray) -> dict:
    if not len(r):
        return {"trades": 0}
    net = r[:, 1]
    days, inv = np.unique(r[:, 0], return_inverse=True)
    x = np.bincount(inv, weights=net - net.mean())
    se = np.sqrt((x ** 2).sum()) / len(net)
    loss = -net[net < 0].sum()
    return {"trades": len(net), "days": len(days), "per_day": round(len(net) / len(days), 1), "win_pct": round(100 * (net > 0).mean(), 1),
            "avg_net": round(net.mean(), 4), "avg_gross": round(r[:, 2].mean(), 4), "total_net": round(net.sum(), 2),
            "pf": round(net[net > 0].sum() / loss, 3) if loss else None, "t_day": round(net.mean() / se, 2) if se else None,
            "median_hold_s": float(np.median(r[:, 3]))}


def main() -> int:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists: this study was already run once")
    head = PREREG.format(now=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), stale=STALE_S, cool=COOLDOWN_S)
    OUT.write_text(head, encoding="utf-8")
    got = {v: {} for v in VARIANTS}
    with ProcessPoolExecutor(4) as ex:
        for ym, res in ex.map(run_month, list(months())):
            for v in VARIANTS:
                got[v][ym] = res[v]
            print(ym, {v: len(res[v]) for v in VARIANTS}, flush=True)
    lines, table = ["", "RESULTS (USD per 0.01 lot)"], {}
    for v in VARIANTS:
        a = np.concatenate([x for ym, x in got[v].items() if ym <= SELECT_UNTIL])
        b = np.concatenate([x for ym, x in got[v].items() if ym > SELECT_UNTIL])
        table[v] = {"2021-2024": stats(a), "2025-2026/04": stats(b)}
        for k, s in table[v].items():
            lines.append(f"{v:15} {k:13} {json.dumps(s)}")
        for y in range(2021, 2027):
            lines.append(f"    {y}: {json.dumps(stats(np.concatenate([x for ym, x in got[v].items() if ym[0] == y])))}")
    elig = [v for v in VARIANTS if table[v]["2021-2024"].get("trades", 0) >= 500]
    best = max(elig, key=lambda v: table[v]["2021-2024"]["avg_net"])
    works = all(s["avg_net"] > 0 and (s["t_day"] or 0) > 2 for s in table[best].values())
    lines += ["", f"CHOSEN by the decision rule: {best}. WORKS: {'YES' if works else 'NO'}"]
    OUT.write_text(head + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
