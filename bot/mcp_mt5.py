r"""MCP server: read-only access to the owner's Exness MT5 demo account via BridgeEA.

Register with Claude Code (Windows; registered 2026-11-28):
    claude mcp add --scope user mt5 -- <project folder>\.venv\Scripts\python.exe <project folder>\bot\mcp_mt5.py
(Linux: .venv/bin/python -m bot.mcp_mt5). MT5's Files folder is found automatically
(bot.mt5_bridge.default_files_dir); set MT5_FILES_DIR to override.

There are deliberately NO trading tools here. Trading will be a separate, demo-only,
risk-engine-checked path (PLAN.md M4/M5), never a free-form tool.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp.server.mcpserver import MCPServer  # noqa: E402
from mcp.types import ToolAnnotations  # noqa: E402

from bot.mt5_bridge import TIMEFRAMES, MT5Bridge  # noqa: E402

RO = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=True)

server = MCPServer(
    "mt5",
    title="MetaTrader 5 (Exness demo, read-only)",
    instructions=(
        "Read-only view of the owner's Exness MT5 DEMO account through BridgeEA. "
        "Times marked _server are MT5 server time. server_gmt_offset_minutes is the CURRENT offset only; "
        "it converts recent times, not necessarily times before a broker DST change. "
        "There are no tools that place, modify or close orders."
    ),
)
bridge = MT5Bridge()


@server.tool(annotations=RO)
def mt5_status() -> dict:
    """Is MT5 connected and is BridgeEA running? Includes ping to the broker and server time."""
    age = bridge.heartbeat_age()
    out = {"bridge_heartbeat_age_s": None if age is None else round(age, 1)}
    out.update(bridge.ping())
    return out


@server.tool(annotations=RO)
def mt5_account() -> dict:
    """Account summary: balance, equity, margin, free margin, leverage, currency, demo/real (no login number)."""
    return bridge.account()


@server.tool(annotations=RO)
def mt5_quote(symbol: str) -> dict:
    """Current bid/ask/spread for a symbol, e.g. XAUUSDm or EURUSDm."""
    return bridge.quote(symbol)


@server.tool(annotations=RO)
def mt5_symbol_spec(symbol: str) -> dict:
    """Broker contract spec: contract size, digits, tick value, lot limits, stop/freeze levels, swaps, sessions."""
    return bridge.spec(symbol)


@server.tool(annotations=RO)
def mt5_positions() -> dict:
    """Open positions with entry, SL/TP, current price and floating profit."""
    return bridge.positions()


@server.tool(annotations=RO)
def mt5_orders() -> dict:
    """Pending orders."""
    return bridge.orders()


@server.tool(annotations=RO)
def mt5_history(days: int = 7) -> dict:
    """Closed deals of the last `days` days (max 1000 rows)."""
    return bridge.history(days)


@server.tool(annotations=RO)
def mt5_rates(symbol: str, timeframe: str = "M5", count: int = 100) -> dict:
    """Recent OHLC bars from MT5. timeframe: M1, M5, M15, M30, H1, H4 or D1; count 1..10000."""
    return bridge.rates(symbol, timeframe, count)


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
