import io
from datetime import date, time

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from bot.config import load_settings, load_symbols
from bot.data.bars import build_bars
from bot.data.exness_ticks import clean_ticks, iter_months, month_url, read_exness_csv
from bot.data.quality import month_quality
from bot.sessions import (
    LONDON_SESSION, NEW_YORK_SESSION, flat_deadline_utc, rollover_utc, trading_day_of, trading_days_of,
)

UTC = "UTC"


def T(s):
    return pd.Timestamp(s, tz=UTC)


# ---------------------------------------------------------------- downloader / parsing

def test_iter_months_crosses_year():
    assert iter_months("2025-11", "2026-02") == [(2025, 11), (2025, 12), (2026, 1), (2026, 2)]
    assert iter_months("2026-03", "2026-03") == [(2026, 3)]


def test_month_url():
    assert month_url("XAUUSDm", 2025, 1) == (
        "https://ticks.ex2archive.com/ticks/XAUUSDm/2025/01/Exness_XAUUSDm_2025_01.zip")


CSV = b'''"Exness","Symbol","Timestamp","Bid","Ask"
"exness","XAUUSDm","2025-01-01 23:05:07.737Z",2625.179,2625.339
"exness","XAUUSDm","2025-01-01 23:05:09Z",2625.114,2625.274
"exness","XAUUSDm","2025-01-01 23:05:08.5Z",2625.100,2625.000
"exness","XAUUSDm","2025-01-01 23:05:08.9Z",2625.150,2625.310
"exness","XAUUSDm","2025-01-01 23:05:10.000Z",0,2625.310
'''


def test_read_and_clean():
    t = read_exness_csv(io.BytesIO(CSV))
    assert t.schema.field("ts").type == pa.timestamp("ms", tz="UTC")
    assert t.num_rows == 5
    t2, rep = clean_ticks(t)
    # ask < bid row and bid == 0 row are dropped; the out-of-order 08.9 tick gets sorted in
    assert rep.dropped_bad_quote == 2 and rep.resorted
    df = t2.to_pandas()
    assert list(df["ts"]) == [T("2025-01-01 23:05:07.737"), T("2025-01-01 23:05:08.9"), T("2025-01-01 23:05:09")]
    assert (df["ask"] >= df["bid"]).all()


# ---------------------------------------------------------------- bars

def ticks_frame(rows):
    df = pd.DataFrame(rows, columns=["ts", "bid", "ask"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True, format="ISO8601")
    return df.set_index("ts")


def test_bars_ohlc_bid_and_ask_and_holes():
    ticks = ticks_frame([
        ("2025-01-02 10:00:01", 1.0, 1.2),
        ("2025-01-02 10:02:00", 3.0, 3.1),
        ("2025-01-02 10:04:59.999", 0.5, 0.9),
        ("2025-01-02 10:05:00", 2.0, 2.5),   # first tick of the next bar (left-closed)
        ("2025-01-02 10:20:00", 4.0, 4.4),   # 10:10 and 10:15 bars have no ticks -> absent
    ])
    b = build_bars(ticks, "5min")
    assert list(b.index) == [T("2025-01-02 10:00"), T("2025-01-02 10:05"), T("2025-01-02 10:20")]
    first = b.iloc[0]
    assert (first.open, first.high, first.low, first.close) == (1.0, 3.0, 0.5, 0.5)
    assert (first.ask_open, first.ask_high, first.ask_low, first.ask_close) == (1.2, 3.1, 0.9, 0.9)
    assert first.tick_count == 3
    assert first.spread_max == pytest.approx(0.4)
    assert first.close_time == T("2025-01-02 10:05")


def test_bars_reject_naive_index_and_bad_timeframe():
    ticks = ticks_frame([("2025-01-02 10:00:01", 1.0, 1.2)])
    with pytest.raises(ValueError):
        build_bars(ticks.tz_localize(None), "5min")
    with pytest.raises(ValueError):
        build_bars(ticks, "7min")


def test_h4_bars_align_to_utc_midnight():
    ticks = ticks_frame([("2025-01-02 05:30", 1.0, 1.1), ("2025-01-02 09:59", 1.5, 1.6)])
    b = build_bars(ticks, "4h")
    assert list(b.index) == [T("2025-01-02 04:00"), T("2025-01-02 08:00")]


# ---------------------------------------------------------------- sessions / DST

def test_rollover_follows_new_york_dst():
    assert rollover_utc(date(2025, 7, 15)) == T("2025-07-15 21:00")   # EDT
    assert rollover_utc(date(2025, 1, 15)) == T("2025-01-15 22:00")   # EST
    # US switches on 2025-03-09, UK on 2025-03-30: in between, rollover is 21:00 UTC
    assert rollover_utc(date(2025, 3, 12)) == T("2025-03-12 21:00")


def test_trading_day_rolls_at_17_new_york():
    assert trading_day_of(T("2025-01-15 21:59")) == date(2025, 1, 15)
    assert trading_day_of(T("2025-01-15 22:00")) == date(2025, 1, 16)
    assert trading_day_of(T("2025-07-15 20:59")) == date(2025, 7, 15)
    assert trading_day_of(T("2025-07-15 21:00")) == date(2025, 7, 16)
    # Sunday evening ticks belong to Monday
    assert trading_day_of(T("2025-02-02 22:05")) == date(2025, 2, 3)
    idx = pd.DatetimeIndex([T("2025-01-15 21:59"), T("2025-01-15 22:00")])
    assert list(trading_days_of(idx)) == [date(2025, 1, 15), date(2025, 1, 16)]


def test_sessions_keep_local_wall_clock_through_dst_gap_weeks():
    # 2025-03-12: New York already on EDT (UTC-4), London still on GMT (UTC+0)
    assert LONDON_SESSION.window_utc(date(2025, 3, 12))[0] == T("2025-03-12 08:00")
    assert NEW_YORK_SESSION.window_utc(date(2025, 3, 12))[0] == T("2025-03-12 12:00")
    # summer: London BST (UTC+1)
    assert LONDON_SESSION.window_utc(date(2025, 7, 15))[0] == T("2025-07-15 07:00")


def test_flat_deadline_friday_buffer():
    assert flat_deadline_utc(date(2025, 1, 15)) == T("2025-01-15 21:45")
    assert flat_deadline_utc(date(2025, 1, 17)) == T("2025-01-17 21:30")  # Friday


# ---------------------------------------------------------------- quality + config

def test_quality_counts_holes_only_inside_a_trading_day():
    df = pd.DataFrame({
        "ts": pd.to_datetime([
            "2025-01-15 21:30", "2025-01-15 21:31", "2025-01-15 21:50",   # 19 min hole
            "2025-01-15 21:55",                                            # 5 min: not a hole
            "2025-01-15 23:05",                                            # spans rollover: fine
        ], utc=True),
        "bid": [1.0] * 5, "ask": [1.1] * 5,
    })
    q = month_quality(df)
    assert q["holes_over_5min"] == 1
    assert q["max_hole_min"] == pytest.approx(19)
    assert q["trading_days"] == 2


def test_config_loads_and_specs_are_flagged_unverified():
    s = load_settings()
    syms = load_symbols()
    assert s["risk"]["risk_per_trade_pct"] <= 2.0
    assert syms["XAUUSDm"].contract_size == 100 and syms["EURUSDm"].contract_size == 100000
    assert not any(spec.verified for spec in syms.values())


def test_load_ticks_empty_range_returns_empty_frame(tmp_path):
    from bot.data.exness_ticks import load_ticks
    df = load_ticks("XAUUSDm", "2025-02-01", "2025-02-01", cache_dir=tmp_path)
    assert len(df) == 0 and str(df.index.tz) == "UTC"
