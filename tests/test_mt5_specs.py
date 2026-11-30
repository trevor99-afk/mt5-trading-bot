import json
import shutil

import pytest

from bot.config import CONFIG_DIR, load_settings, load_symbols

SERVER = load_settings()["account"]["mt5_server"]   # the configured demo server
from bot.mt5_specs import import_specs, load_export


def export(**over):
    gold = {"description": "Gold vs US Dollar", "contract_size": 100.0, "digits": 3, "point": 0.001,
            "tick_size": 0.001, "tick_value": 0.1, "volume_min": 0.01, "volume_step": 0.01, "volume_max": 200.0,
            "stops_level_points": 0, "profit_currency": "USD", "margin_currency": "USD",
            "calc_mode": "SYMBOL_CALC_MODE_CFDLEVERAGE", "trade_sessions_server_time": {"mon": [["00:00", "24:00"]]}}
    eur = {"description": "Euro vs US Dollar", "contract_size": 100000.0, "digits": 5, "point": 0.00001,
           "tick_size": 0.00001, "tick_value": 1.0, "volume_min": 0.01, "volume_step": 0.01, "volume_max": 200.0,
           "profit_currency": "USD", "margin_currency": "EUR", "calc_mode": "SYMBOL_CALC_MODE_FOREX"}
    e = {"exported_at_gmt": "2026.11.24 21:00:00", "server_gmt_offset_minutes": 0,
         "account": {"server": SERVER, "company": "Exness", "currency": "USD", "leverage": 2000,
                     "trade_mode": "ACCOUNT_TRADE_MODE_DEMO"},
         "symbols": {"XAUUSDm": gold, "EURUSDm": eur}}
    for k, v in over.items():
        e[k] = v
    return e


@pytest.fixture
def cfg(tmp_path):
    d = tmp_path / "config"
    shutil.copytree(CONFIG_DIR, d)
    return d


def write(tmp_path, data, enc="utf-8"):
    p = tmp_path / "symbol_specs.json"
    p.write_bytes(json.dumps(data).encode(enc))
    return p


def test_import_marks_specs_verified_and_keeps_raw_export(tmp_path, cfg):
    rep = import_specs(write(tmp_path, export()), config_dir=cfg)
    assert rep["written"] and not rep["issues"]
    specs = load_symbols(cfg / "symbols.toml")
    assert specs["XAUUSDm"].verified and specs["EURUSDm"].verified
    assert specs["XAUUSDm"].contract_size == 100 and specs["XAUUSDm"].digits == 3
    raw = json.loads((cfg / "broker_specs.json").read_text())
    assert raw["symbols"]["XAUUSDm"]["trade_sessions_server_time"]["mon"] == [["00:00", "24:00"]]


def test_differences_are_reported(tmp_path, cfg):
    e = export()
    e["symbols"]["XAUUSDm"]["volume_max"] = 50.0
    rep = import_specs(write(tmp_path, e), dry_run=True, config_dir=cfg)
    assert "XAUUSDm.volume_max: 200.0 -> 50.0" in rep["changes"] and not rep["written"]


def test_inconsistent_tick_value_blocks_import(tmp_path, cfg):
    e = export()
    e["symbols"]["XAUUSDm"]["tick_value"] = 1.0     # would mean 1,000 oz per lot, not 100
    rep = import_specs(write(tmp_path, e), config_dir=cfg)
    assert not rep["written"] and any("tick_value" in i for i in rep["issues"])


def test_real_account_and_wrong_currency_are_refused(tmp_path, cfg):
    e = export()
    e["account"]["trade_mode"] = "ACCOUNT_TRADE_MODE_REAL"
    e["account"]["currency"] = "EUR"
    rep = import_specs(write(tmp_path, e), config_dir=cfg)
    assert not rep["written"]
    assert any("REAL account" in i for i in rep["issues"])
    assert any("currency" in i for i in rep["issues"])


def test_reads_utf16_files_written_by_mt5(tmp_path):
    p = write(tmp_path, export(), enc="utf-16")
    assert load_export(p)["account"]["server"] == SERVER
