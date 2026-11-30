"""Import the broker's real symbol specs exported by mql5/ExportSymbolSpecs.mq5.

    python -m bot.mt5_specs import            # finds symbol_specs.json in ~/.mt5 automatically
    python -m bot.mt5_specs import FILE --dry-run

What it does:
- shows every value that differs from config/symbols.toml (the unverified defaults),
- checks the export is consistent with the simulator's P&L model
  (tick_value == tick_size x contract_size when profit currency == account currency),
- checks account currency / server against config/settings.toml and refuses to mark a
  REAL account's specs without --allow-real,
- rewrites config/symbols.toml with verified = true and keeps the full raw export
  (trading sessions, stop/freeze levels, margin, swaps, server GMT offset) in
  config/broker_specs.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

from bot.config import CONFIG_DIR, load_settings

MT5_PREFIX = Path.home() / ".mt5"
CORE_FIELDS = ["contract_size", "digits", "point", "volume_min", "volume_step", "volume_max",
               "profit_currency", "margin_currency"]


def find_export(prefix: Path | None = None, name: str = "symbol_specs.json") -> Path:
    """Newest export: Windows terminal data folders (%APPDATA%/MetaQuotes/Terminal/*/MQL5/Files),
    or the Wine prefix on Linux."""
    if prefix is None:
        if os.name == "nt":
            from bot.mt5_bridge import windows_terminals_dir
            prefix, pattern = windows_terminals_dir(), f"*/MQL5/Files/{name}"
        else:
            prefix, pattern = MT5_PREFIX, f"drive_c/**/MQL5/Files/{name}"
    else:
        pattern = f"drive_c/**/MQL5/Files/{name}"
    hits = sorted(Path(prefix).glob(pattern), key=lambda p: p.stat().st_mtime)
    if not hits:
        raise FileNotFoundError(f"no {name} under {prefix}; run ExportSymbolSpecs in MT5 first")
    return hits[-1]


def load_export(path: Path) -> dict:
    # MT5 writes ANSI text; tolerate a UTF-8 BOM / UTF-16 just in case
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            return json.loads(raw.decode(enc))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    raise ValueError(f"{path} is not valid JSON")


def check(export: dict, settings: dict) -> list[str]:
    """Problems that must be read before trusting the export (empty list = all good)."""
    issues = []
    acct = export.get("account", {})
    want_ccy = settings["account"]["currency"]
    if acct.get("currency") != want_ccy:
        issues.append(f"account currency {acct.get('currency')!r} != settings {want_ccy!r}")
    want_srv = settings["account"].get("mt5_server")
    if want_srv and acct.get("server") != want_srv:
        issues.append(f"MT5 server {acct.get('server')!r} != settings {want_srv!r}")
    for sym, s in export.get("symbols", {}).items():
        if "error" in s:
            issues.append(f"{sym}: {s['error']}")
            continue
        if s.get("profit_currency") == acct.get("currency") and s.get("tick_size", 0) > 0:
            model = s["tick_size"] * s["contract_size"]
            if not math.isclose(model, s.get("tick_value", -1), rel_tol=1e-6):
                issues.append(f"{sym}: tick_value {s.get('tick_value')} != tick_size x contract_size {model} "
                              "(the simulator's P&L model would be wrong)")
        if s.get("calc_mode") not in ("SYMBOL_CALC_MODE_FOREX", "SYMBOL_CALC_MODE_CFDLEVERAGE",
                                      "SYMBOL_CALC_MODE_CFD", "SYMBOL_CALC_MODE_FOREX_NO_LEVERAGE"):
            issues.append(f"{sym}: unexpected calc mode {s.get('calc_mode')}")
    return issues


def diff(export: dict, current: dict) -> list[str]:
    lines = []
    for sym, s in export.get("symbols", {}).items():
        cur = current.get(sym)
        if cur is None:
            lines.append(f"{sym}: new symbol")
            continue
        for k in CORE_FIELDS:
            if k in s and s[k] != cur.get(k):
                lines.append(f"{sym}.{k}: {cur.get(k)!r} -> {s[k]!r}")
    return lines


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(int(v)) if float(v).is_integer() and not isinstance(v, bool) and abs(v) < 1e15 else repr(float(v))
    return json.dumps(str(v))


def render_symbols_toml(export: dict, current_raw: dict) -> str:
    acct = export.get("account", {})
    out = [
        "# Per-symbol contract specs used by the simulator and the risk engine.",
        f"# Imported from MT5 ({acct.get('company', '?')}, server {acct.get('server', '?')}, "
        f"{acct.get('trade_mode', '?')}) at {export.get('exported_at_gmt', '?')} GMT",
        "# by python -m bot.mt5_specs import. Full export: config/broker_specs.json.",
        "",
    ]
    names = list(export.get("symbols", {})) + [n for n in current_raw if n not in export.get("symbols", {})]
    for sym in names:
        s = export.get("symbols", {}).get(sym)
        out.append(f"[{sym}]")
        if s is None or "error" in s:   # keep the old (unverified) entry
            for k, v in current_raw[sym].items():
                out.append(f"{k} = {_toml_value(v)}")
        else:
            out.append(f"description = {_toml_value(s.get('description', ''))}")
            for k in CORE_FIELDS:
                v = s[k]
                if k == "digits":
                    v = int(v)
                out.append(f"{k} = {_toml_value(v)}")
            out.append("verified = true")
        out.append("")
    return "\n".join(out)


def import_specs(path: Path, dry_run: bool = False, allow_real: bool = False,
                 config_dir: Path = CONFIG_DIR) -> dict:
    import tomllib
    export = load_export(path)
    settings = load_settings(config_dir / "settings.toml")
    current_raw = tomllib.loads((config_dir / "symbols.toml").read_text(encoding="utf-8"))
    issues = check(export, settings)
    changes = diff(export, current_raw)
    real = export.get("account", {}).get("trade_mode") == "ACCOUNT_TRADE_MODE_REAL"
    report = {"file": str(path), "issues": issues, "changes": changes, "real_account": real, "written": False}
    if real and not allow_real:
        report["issues"].append("REAL account: refusing to import without --allow-real (use the demo)")
    if dry_run or report["issues"]:
        return report
    (config_dir / "symbols.toml").write_text(render_symbols_toml(export, current_raw), encoding="utf-8")
    (config_dir / "broker_specs.json").write_text(json.dumps(export, indent=2) + "\n")
    report["written"] = True
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    imp = sub.add_parser("import")
    imp.add_argument("file", nargs="?", type=Path)
    imp.add_argument("--dry-run", action="store_true")
    imp.add_argument("--allow-real", action="store_true")
    a = ap.parse_args(argv)
    path = a.file or find_export()
    rep = import_specs(path, a.dry_run, a.allow_real)
    print(f"export: {rep['file']}")
    print("changes vs current config:" if rep["changes"] else "no changes vs current config")
    for c in rep["changes"]:
        print("  " + c)
    for i in rep["issues"]:
        print("  PROBLEM: " + i)
    print("written: config/symbols.toml + config/broker_specs.json" if rep["written"]
          else "nothing written" + (" (dry run)" if a.dry_run else ""))
    return 1 if rep["issues"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
