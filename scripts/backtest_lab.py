r"""Backtest lab: run a strategy on the recorded Exness ticks and see the trades on a chart.

    .venv\Scripts\python.exe scripts\backtest_lab.py                 # opens http://127.0.0.1:8765
    .venv\Scripts\python.exe scripts\backtest_lab.py --no-browser --port 8800

A viewer around bot.backtest.runner.backtest (the same engine walkforward.py uses); it has no
simulator of its own. What it enforces, on the server side:
- The final holdout (settings: validation.holdout_start) is refused, for runs and for chart bars,
  and the engine gets a tick store in which it does not exist (tick_end). A run whose last trade
  could only close inside it fails.
- Every run that computes a result is in reports/trials.jsonl (role "explore") before it is shown.
  The identical run (same inputs, settings and code) is recorded once, also after a restart or in
  a second window. The record names the code that was loaded when the lab started.
- It never imports bot.live or the MT5 bridge: it cannot place, change or close an order.
- It listens on 127.0.0.1 only and refuses requests from other sites.

A good-looking run here proves nothing by itself: parameters picked by looking at results are
curve-fit. Only scripts/walkforward.py and its gate can pass a strategy.

To add a strategy: write it in bot/strategies/ (with a look-ahead test), add it to
walkforward.make_strategy_class, then list it in STRATEGIES below.
"""

from __future__ import annotations

import argparse
import copy
import csv
import functools
import hashlib
import io
import json
import math
import sys
import threading
import traceback
import webbrowser
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bot.backtest.runner import backtest, load_bars, utc  # noqa: E402
from bot.config import RISK_PER_TRADE_HARD_CAP_PCT, load_settings, load_symbols  # noqa: E402
from bot.data.exness_ticks import DEFAULT_CACHE, iter_months  # noqa: E402
from bot.sessions import trading_day_of, trading_days_of  # noqa: E402
from bot.validation.trial_log import DEFAULT_TRIAL_LOG, code_fingerprint, count_trials, log_trial  # noqa: E402
from scripts.walkforward import make_strategy_class  # noqa: E402

ASSETS = Path(__file__).resolve().parent / "backtest_lab_assets"
STATIC = {   # the only files ever served
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/vendor/lightweight-charts.js": ("vendor/lightweight-charts-5.3.0.js", "text/javascript; charset=utf-8"),
    "/vendor/LICENSE.txt": ("vendor/lightweight-charts-LICENSE.txt", "text/plain; charset=utf-8"),
}
SESSIONS = ("london", "new_york")
WARMUP_DAYS = 30                      # runner.backtest default: bars before the start date
MAX_BODY = 64 * 1024
CODE = code_fingerprint()             # of the code this process runs: bot/ can change on disk later
MAX_RESULTS = 20
GAP_S = 1800                          # an open trade without quotes for longer is flagged
MAX_BARS = 12_000                     # per chart request
DAY = pd.Timedelta(days=1)
TF = {"1m": "1min", "5m": "5min", "15m": "15min", "1h": "1h", "4h": "4h", "1D": "1D"}


def _int(label, default, lo, hi, step=1):
    return {"label": label, "type": "int", "default": default, "min": lo, "max": hi, "step": step}


def _num(label, default, lo, hi, step):
    return {"label": label, "type": "float", "default": default, "min": lo, "max": hi, "step": step}


def _choice(label, default, choices):
    return {"label": label, "type": "choice", "default": default, "choices": list(choices)}


# log_name = Strategy.name, the key used in the trial log. Parameter names and defaults must match
# the strategy constructors (tests/test_backtest_lab.py checks this).
STRATEGIES = {
    "orb": {
        "label": "Opening range breakout", "log_name": "orb", "modes": [],
        "about": "Trades the first 5-minute close outside the range formed after the session opens.",
        "params": {
            "range_minutes": _int("Range length (min)", 30, 5, 240, 5),
            "buffer_frac": _num("Breakout buffer (x range)", 0.1, 0.0, 2.0, 0.05),
            "stop": _choice("Stop", "opposite", ("opposite", "mid")),
            "tp_r": _num("Target (R)", 1.5, 0.1, 20.0, 0.1),
            "lookback_days": _int("Range history (days)", 20, 1, 250),
            "min_width_ratio": _num("Min range width (x median)", 0.5, 0.0, 10.0, 0.1),
            "max_width_ratio": _num("Max range width (x median)", 2.0, 0.1, 100.0, 0.1),
            "last_entry_minutes": _int("Last entry (min after open)", 180, 5, 480, 5),
        },
    },
    "pullback": {
        "label": "Trend pullback", "log_name": "pullback", "modes": [],
        "about": "Follows the 1-hour EMA trend and enters when a 5-minute pullback ends.",
        "params": {
            "htf_ema": _int("Trend EMA (1h bars)", 50, 2, 300),
            "htf_slope_bars": _int("Trend slope (1h bars)", 5, 1, 100),
            "fast_ema": _int("Pullback EMA (5m bars)", 20, 2, 300),
            "max_pullback_bars": _int("Max pullback (bars)", 12, 1, 200),
            "swing_bars": _int("Swing for stop (bars)", 10, 1, 200),
            "atr_bars": _int("ATR (bars)", 14, 2, 200),
            "atr_buffer": _num("Stop buffer (x ATR)", 0.25, 0.0, 10.0, 0.05),
            "tp_r": _num("Target (R)", 2.0, 0.1, 20.0, 0.1),
            "last_entry_minutes": _int("Last entry (min after open)", 360, 5, 480, 5),
        },
    },
    "pivot": {
        "label": "Daily pivot", "log_name": "daily_pivot", "modes": ["fade", "breakout"],
        "about": "Pivot levels from the previous trading day; pre-registered rules, nothing to tune.",
        "params": {},
    },
}


class LabError(ValueError):
    """Bad request: the message is shown to the user."""


# ---------------------------------------------------------------------- limits and input checks
def period_limits(settings: dict) -> tuple[pd.Timestamp, pd.Timestamp]:
    """[first allowed start, last allowed end): development data only."""
    v = settings["validation"]
    return utc(v["data_start"]), min(utc(v["holdout_start"]), utc(v["data_end"]))


def _number(v, name: str, lo: float, hi: float, integer: bool = False):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise LabError(f"{name} must be a number")
    if not lo <= v <= hi:                 # also rejects NaN, infinities and huge integers
        raise LabError(f"{name} must be between {lo:g} and {hi:g}")
    if integer and v != int(v):
        raise LabError(f"{name} must be a whole number")
    return int(v) if integer else float(v)


def _date(v, name: str) -> pd.Timestamp:
    """Dates only (YYYY-MM-DD, UTC midnight): no times or zones that could slip past the holdout."""
    if not isinstance(v, str) or len(v) != 10 or not v.isascii():
        raise LabError(f"{name} must be a date like 2024-01-31")
    try:
        return pd.Timestamp(pd.to_datetime(v, format="%Y-%m-%d")).tz_localize("UTC")
    except (ValueError, TypeError) as e:
        raise LabError(f"{name} must be a date like 2024-01-31") from e


def parse_request(body: dict, settings: dict, symbols: dict) -> dict:
    """Validated, canonical run request (JSON-safe). Unknown keys are errors, never ignored."""
    if not isinstance(body, dict):
        raise LabError("request must be a JSON object")
    known = {"strategy", "symbol", "session", "mode", "params", "start", "end", "equity", "risk_pct",
             "spread_mult", "latency_ms", "slippage_points", "kill_switch"}
    extra = set(body) - known
    if extra:
        raise LabError(f"unknown field: {sorted(map(str, extra))[0]}")
    name = body.get("strategy")
    if not isinstance(name, str) or name not in STRATEGIES:
        raise LabError(f"strategy must be one of {', '.join(STRATEGIES)}")
    spec = STRATEGIES[name]
    symbol, session, mode = body.get("symbol"), body.get("session"), body.get("mode")
    if not isinstance(symbol, str) or symbol not in settings["account"]["symbols"] or symbol not in symbols:
        raise LabError(f"symbol must be one of {', '.join(settings['account']['symbols'])}")
    if session not in SESSIONS:
        raise LabError(f"session must be one of {', '.join(SESSIONS)}")
    if spec["modes"]:
        if mode not in spec["modes"]:
            raise LabError(f"mode must be one of {', '.join(spec['modes'])}")
    elif mode is not None:
        raise LabError(f"{name} has no mode")

    given = body.get("params", {})
    if not isinstance(given, dict):
        raise LabError("params must be an object")
    unknown = set(given) - set(spec["params"])
    if unknown:
        raise LabError(f"unknown parameter for {name}: {sorted(map(str, unknown))[0]}")
    params = {}
    for key, p in spec["params"].items():
        v = given.get(key, p["default"])
        if p["type"] == "choice":
            if v not in p["choices"]:
                raise LabError(f"{key} must be one of {', '.join(p['choices'])}")
        else:
            v = _number(v, key, p["min"], p["max"], p["type"] == "int")
            if p["type"] == "int" and p["step"] > 1 and v % p["step"]:
                raise LabError(f"{key} must be a multiple of {p['step']}")
        params[key] = v
    if name == "orb" and params["min_width_ratio"] > params["max_width_ratio"]:
        raise LabError("min_width_ratio must not be above max_width_ratio")

    start, end = _date(body.get("start"), "start"), _date(body.get("end"), "end")
    first, limit = period_limits(settings)
    if end > limit:
        raise LabError(f"end is after {limit.date()}: the final holdout stays untouched until one "
                       "candidate is frozen (team rule)")
    if start < first:
        raise LabError(f"start must be {first.date()} or later")
    if not start < end:
        raise LabError("start must be before end")

    ex, risk = settings["execution"], settings["risk"]
    kill = body.get("kill_switch", True)
    if not isinstance(kill, bool):
        raise LabError("kill_switch must be true or false")
    return {
        "strategy": name, "symbol": symbol, "session": session, "mode": mode, "params": params,
        "start": str(start.date()), "end": str(end.date()),
        "equity": _number(body.get("equity", 10_000), "equity", 10, 10_000_000),
        "risk_pct": _number(body.get("risk_pct", risk["risk_per_trade_pct"]), "risk_pct", 0.01,
                            RISK_PER_TRADE_HARD_CAP_PCT),
        # never faster or cheaper than the configured account: that would flatter the result
        "spread_mult": _number(body.get("spread_mult", ex["spread_mult"]), "spread_mult",
                               ex["spread_mult"], 10),
        "latency_ms": _number(body.get("latency_ms", ex["latency_ms"]), "latency_ms",
                              ex["latency_ms"], 60_000, True),
        "slippage_points": _number(body.get("slippage_points", ex["slippage_points"]),
                                   "slippage_points", ex["slippage_points"], 100_000),
        "kill_switch": kill,
    }


def check_months(symbol: str, a, b, cache: Path = DEFAULT_CACHE) -> None:
    """Every month of [a, b) must be downloaded."""
    a, e = utc(a), utc(b) - pd.Timedelta(milliseconds=1)
    missing = [f"{y}-{m:02d}" for y, m in iter_months(f"{a.year}-{a.month:02d}", f"{e.year}-{e.month:02d}")
               if not (Path(cache) / symbol / f"{y:04d}-{m:02d}.parquet").exists()]
    if missing:
        raise LabError(f"tick data missing for {symbol}: {', '.join(missing[:6])}. Download it with "
                       "python -m bot.data.exness_ticks")


def run_settings(req: dict, settings: dict) -> dict:
    s = copy.deepcopy(settings)
    s["risk"]["risk_per_trade_pct"] = req["risk_pct"]
    if not req["kill_switch"]:
        s["risk"]["max_drawdown_pct"] = 100.0      # as walkforward.py does for research runs
    s["execution"].update(spread_mult=req["spread_mult"], latency_ms=req["latency_ms"],
                          slippage_points=req["slippage_points"])
    return s


# ---------------------------------------------------------------------- results
def _clean(v):
    """JSON-safe: numpy -> python, timestamps -> epoch seconds, NaN/inf -> None."""
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if v is None or isinstance(v, (str, bool)):
        return v
    if v is pd.NaT:
        return None
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, (pd.Timestamp, np.datetime64)):
        return utc(v).timestamp()
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v) if math.isfinite(v) else None
    return str(v)


TRADE_COLS = ["side", "signal_time", "entry_time", "entry", "volume", "sl", "tp", "exit_time", "exit",
              "reason", "commission", "pnl", "risk", "r", "equity_after", "max_gap_s"]


def _trades(df: pd.DataFrame) -> list[dict]:
    out = []
    for i, row in enumerate(df.to_dict("records") if len(df) else []):
        t = {"n": i + 1, **{c: _clean(row.get(c)) for c in TRADE_COLS}}
        # trading-day midnight for the daily chart: the page has no New York calendar
        for k in ("entry", "exit"):
            t[f"{k}_day"] = int(pd.Timestamp(trading_day_of(row[f"{k}_time"]), tz="UTC").timestamp())
        out.append(t)
    return out


def run_key(req: dict, settings: dict) -> str:
    """Identity of a run: inputs, settings and the loaded code."""
    key = json.dumps([req, CODE, settings], sort_keys=True, default=str)
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def execute(req: dict, settings: dict, backtest_fn=backtest, log_path: Path = DEFAULT_TRIAL_LOG) -> dict:
    """Run one validated request, log it, and return the JSON-safe result."""
    strategy = make_strategy_class(req["strategy"], req["symbol"], req["session"], req["mode"])(**req["params"])
    s = run_settings(req, settings)
    start, end = utc(req["start"]), utc(req["end"])
    limit = period_limits(settings)[1]
    res, summary = backtest_fn(strategy, [req["symbol"]], start, end, equity=req["equity"], settings=s,
                               warmup_days=WARMUP_DAYS, tick_end=limit)
    if len(res.trades) and res.trades["exit_time"].max() >= limit:
        raise RuntimeError(f"a trade closed after {limit.date()}, inside the holdout: end the test earlier")
    log_trial(strategy, [req["symbol"]], start, end, "explore", summary,
              settings_overrides={"tool": "backtest_lab", "equity": req["equity"],
                                  "kill_switch": req["kill_switch"], "account": s["account"],
                                  "execution": s["execution"], "risk": s["risk"]},
              path=log_path, run_id=run_key(req, settings), fingerprint=CODE)
    trades = res.trades
    by_year = []
    if len(trades):
        g = trades.groupby(pd.DatetimeIndex(trades["exit_time"]).year)["pnl"]
        by_year = [{"year": int(y), "trades": int(len(p)), "pnl": float(p.sum()),
                    "win_rate_pct": float(100 * (p > 0).mean())} for y, p in g]
    summary = {**summary, "no_losing_trades": bool(len(trades) and not (trades["pnl"] < 0).any())}
    return {"request": req, "code_changed": code_fingerprint() != CODE, "summary": _clean(summary), "trades": _trades(trades), "by_year": by_year,
            "gap_limit_s": GAP_S, "gap_trades": int((trades["max_gap_s"] > GAP_S).sum()) if len(trades) else 0,
            "killed_reason": res.killed_reason, "max_drawdown_limit_pct": settings["risk"]["max_drawdown_pct"],
            "log_count": count_trials(STRATEGIES[req["strategy"]]["log_name"], log_path)}


def trades_csv(result: dict) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["n", "symbol", *TRADE_COLS])
    for t in result["trades"]:
        row = {**t, **{c: pd.Timestamp(t[c], unit="s", tz="UTC").isoformat()
                       for c in ("signal_time", "entry_time", "exit_time")}}
        w.writerow([t["n"], result["request"]["symbol"], *(row[c] for c in TRADE_COLS)])
    return buf.getvalue()


# ---------------------------------------------------------------------- chart bars
def resample(b: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Bid OHLC of smaller bars grouped to tf: UTC buckets, except 1D = 17:00 New York trading
    days, labelled by the date's UTC midnight."""
    if tf == "1D":
        key = pd.DatetimeIndex(pd.to_datetime(np.asarray(trading_days_of(b.index)))).tz_localize("UTC")
    else:
        key = b.index.floor(TF[tf])
    g = b.groupby(key)
    return pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(),
                         "low": g["low"].min(), "close": g["close"].last()})


def chart_bars(symbol: str, tf: str, t0: float, t1: float, settings: dict, load=load_bars,
               check=check_months) -> dict:
    """Complete bars with t0 <= open < t1, clamped to the development period."""
    if tf not in TF:
        raise LabError(f"timeframe must be one of {', '.join(TF)}")
    if symbol not in settings["account"]["symbols"]:
        raise LabError("unknown symbol")
    t0, t1 = _number(t0, "from", 0, 4e9), _number(t1, "to", 0, 4e9)
    first, limit = period_limits(settings)
    step = pd.Timedelta(TF[tf])
    a = max(pd.Timestamp(int(t0), unit="s", tz="UTC").floor(step), first)
    b = min(pd.Timestamp(math.ceil(t1), unit="s", tz="UTC").ceil(step), limit)
    info = {"symbol": symbol, "tf": tf, "first": first.timestamp(), "limit": limit.timestamp()}
    if b <= a:
        return {**info, "from": a.timestamp(), "to": a.timestamp(), "bars": []}
    if (b - a) / step > MAX_BARS:
        raise LabError("too many bars requested at once")
    # a trading day starts the evening before: read around the span, keep complete days only
    lo, hi = (a - 2 * DAY, min(b + 2 * DAY, limit)) if tf == "1D" else (a, b)
    check(symbol, lo, hi)
    bars = load(symbol, "1min" if tf == "1m" else "5min", lo, hi)
    if tf not in ("1m", "5m") and len(bars):
        bars = resample(bars, tf)
    bars = bars[(bars.index >= a) & (bars.index < b)]
    t = bars.index.as_unit("ns").asi8 // 10**9
    rows = [[int(x), float(o), float(h), float(lw), float(c)] for x, o, h, lw, c in
            zip(t, bars["open"], bars["high"], bars["low"], bars["close"])]
    return {**info, "from": a.timestamp(), "to": b.timestamp(), "bars": rows}


# ---------------------------------------------------------------------- jobs
class Lab:
    """One backtest at a time; finished results are kept in memory and reused."""

    def __init__(self, settings=None, symbols=None, backtest_fn=backtest, log_path=DEFAULT_TRIAL_LOG,
                 check=check_months, load=load_bars):
        self.settings = settings or load_settings()
        self.symbols = symbols or load_symbols()
        self.backtest_fn, self.log_path, self.check, self.load = backtest_fn, log_path, check, load
        self.lock = threading.Lock()
        self.results: OrderedDict[str, dict] = OrderedDict()
        self.errors: OrderedDict[str, str] = OrderedDict()
        self.running: str | None = None

    def meta(self) -> dict:
        first, limit = period_limits(self.settings)
        ex, risk, acct = (self.settings[k] for k in ("execution", "risk", "account"))
        return {
            "strategies": {k: {**{x: v[x] for x in ("label", "about", "modes", "params")},
                               "log_count": count_trials(v["log_name"], self.log_path)}
                           for k, v in STRATEGIES.items()},
            "symbols": [{"name": s, "digits": self.symbols[s].digits,
                         "description": self.symbols[s].description, "verified": self.symbols[s].verified}
                        for s in acct["symbols"] if s in self.symbols],
            "sessions": list(SESSIONS), "timeframes": list(TF), "currency": acct["currency"],
            "first": str(first.date()), "limit": str(limit.date()),
            "defaults": {"equity": 10_000, "risk_pct": risk["risk_per_trade_pct"],
                         "spread_mult": ex["spread_mult"], "latency_ms": ex["latency_ms"],
                         "slippage_points": ex["slippage_points"],
                         "max_drawdown_pct": risk["max_drawdown_pct"]},
            "risk_cap": RISK_PER_TRADE_HARD_CAP_PCT,
        }

    def submit(self, body: dict) -> dict:
        req = parse_request(body, self.settings, self.symbols)
        self.check(req["symbol"], utc(req["start"]) - pd.Timedelta(days=WARMUP_DAYS), utc(req["end"]))
        rid = run_key(req, self.settings)
        with self.lock:
            if rid in self.results:
                return {"id": rid, "status": "done"}
            if self.running == rid:
                return {"id": rid, "status": "running"}
            if self.running:
                raise LabError("another backtest is still running")
            self.running = rid
            self.errors.pop(rid, None)
        threading.Thread(target=self._work, args=(rid, req), daemon=True).start()
        return {"id": rid, "status": "running"}

    def _work(self, rid: str, req: dict) -> None:
        result, error = None, "no result"
        try:
            result = execute(req, self.settings, self.backtest_fn, self.log_path)
        except Exception as e:                       # shown in the page, details in the console
            traceback.print_exc()
            error = f"{type(e).__name__}: {e}"
        finally:
            with self.lock:
                box, value = (self.results, {"id": rid, **result}) if result is not None else (self.errors, error)
                box[rid] = value
                while len(box) > MAX_RESULTS:
                    box.popitem(last=False)
                self.running = None

    def status(self, rid: str) -> dict:
        with self.lock:
            if rid in self.results:
                return {"id": rid, "status": "done", "result": self.results[rid]}
            if rid and rid == self.running:
                return {"id": rid, "status": "running"}
            if rid in self.errors:
                return {"id": rid, "status": "error", "error": self.errors[rid]}
        raise LabError("unknown run (was the lab restarted?): run it again")


# ---------------------------------------------------------------------- HTTP (127.0.0.1 only)
CSP = ("default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
       "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


class Handler(BaseHTTPRequestHandler):
    lab: Lab
    server_version = "BacktestLab"
    sys_version = ""
    timeout = 30

    def log_message(self, *args):
        pass

    def _send(self, code: int, body: bytes, ctype: str, headers: dict | None = None) -> None:
        self.send_response(code)
        for k, v in {"Content-Type": ctype, "Content-Length": str(len(body)), "Cache-Control": "no-store",
                     "X-Content-Type-Options": "nosniff", "Content-Security-Policy": CSP,
                     "Referrer-Policy": "no-referrer", **(headers or {})}.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj, allow_nan=False).encode(), "application/json; charset=utf-8")

    def _local(self) -> bool:
        """Only this PC's own page: blocks DNS rebinding (Host) and other sites (Origin)."""
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        ok = self.headers.get("Host") in hosts and (origin is None or origin in {f"http://{h}" for h in hosts})
        if not ok:
            self._json(403, {"error": "forbidden"})
        return ok

    def _guard(self, fn) -> None:
        try:
            fn()
        except LabError as e:
            self._json(400, {"error": str(e)})
        except (ConnectionError, TimeoutError):
            pass
        except Exception as e:
            traceback.print_exc()
            self._json(500, {"error": f"{type(e).__name__}: {e}"})

    def do_GET(self):
        if self._local():
            self._guard(self._get)

    def _get(self) -> None:
        u = urlsplit(self.path)
        q = {k: v[-1] for k, v in parse_qs(u.query).items()}
        if u.path in STATIC:
            name, ctype = STATIC[u.path]
            return self._send(200, (ASSETS / name).read_bytes(), ctype)
        if u.path == "/api/meta":
            return self._json(200, self.lab.meta())
        if u.path == "/api/run":
            return self._json(200, self.lab.status(q.get("id", "")))
        if u.path == "/api/bars":
            try:
                t0, t1 = float(q.get("from", "")), float(q.get("to", ""))
            except ValueError:
                raise LabError("from and to must be numbers") from None
            return self._json(200, chart_bars(q.get("symbol", ""), q.get("tf", ""), t0, t1,
                                              self.lab.settings, self.lab.load, self.lab.check))
        if u.path == "/api/trades.csv":
            st = self.lab.status(q.get("id", ""))
            if st["status"] != "done":
                raise LabError("that run has no result")
            return self._send(200, trades_csv(st["result"]).encode(), "text/csv; charset=utf-8",
                              {"Content-Disposition": f'attachment; filename="backtest_{st["id"]}.csv"'})
        self._json(404, {"error": "not found"})

    def do_POST(self):
        if self._local():
            self._guard(self._post)

    def _post(self) -> None:
        if urlsplit(self.path).path != "/api/run":
            return self._json(404, {"error": "not found"})
        if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
            return self._json(415, {"error": "send application/json"})
        try:
            n = int(self.headers.get("Content-Length") or "")
        except ValueError:
            raise LabError("missing Content-Length") from None
        if not 0 < n <= MAX_BODY:
            raise LabError("request too large or empty")
        try:
            body = json.loads(self.rfile.read(n))
        except (ValueError, RecursionError):
            raise LabError("request is not valid JSON") from None
        self._json(200, self.lab.submit(body))


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # on Windows SO_REUSEADDR would let a second program take over the same port
    allow_reuse_address = False


def make_server(lab: Lab, port: int) -> Server:
    return Server(("127.0.0.1", port), type("LabHandler", (Handler,), {"lab": lab}))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Backtest lab: local backtest and chart page")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)
    try:
        server = make_server(Lab(), args.port)
    except OSError as e:
        print(f"cannot open port {args.port} ({e}). Is the lab already running? Try --port 8766", flush=True)
        return 1
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Backtest lab: {url}   (Ctrl+C stops it)", flush=True)
    if not args.no_browser:
        threading.Timer(0.5, functools.partial(webbrowser.open, url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
