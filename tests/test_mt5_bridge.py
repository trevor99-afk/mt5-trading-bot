"""Bridge client + MCP server, tested against a fake BridgeEA (a thread answering files)."""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from bot.mt5_bridge import BridgeError, MT5Bridge

ROOT = Path(__file__).resolve().parents[1]


class FakeEA:
    """Answers bridge requests like BridgeEA would (canned data)."""

    def __init__(self, files_dir: Path):
        self.req = files_dir / "bridge" / "req"
        self.resp = files_dir / "bridge" / "resp"
        self.hb = files_dir / "bridge" / "heartbeat.json"
        self.req.mkdir(parents=True, exist_ok=True)
        self.resp.mkdir(parents=True, exist_ok=True)
        self.seen: list[str] = []
        self._stop = threading.Event()
        self.t = threading.Thread(target=self._loop, daemon=True)

    def answer(self, line: str) -> dict:
        cmd, *args = line.split()
        if cmd == "ping":
            return {"ok": True, "connected": True, "ping_ms": 164.6, "bridge": "read-only"}
        if cmd == "account":
            return {"server": "DEMO-SERVER", "currency": "USD", "trade_mode": "ACCOUNT_TRADE_MODE_DEMO",
                    "balance": 10000.0, "equity": 10000.0}
        if cmd == "quote":
            return {"symbol": args[0], "bid": 2625.179, "ask": 2625.339, "spread": 0.16}
        return {"error": f"unknown command {cmd} (read-only bridge)"}

    def _loop(self):
        while not self._stop.is_set():
            self.hb.write_text("{}")
            for f in self.req.glob("*.req"):
                line = f.read_text().strip()
                f.unlink()
                self.seen.append(line)
                (self.resp / (f.stem + ".json.tmp")).write_text(json.dumps(self.answer(line)))
                (self.resp / (f.stem + ".json.tmp")).replace(self.resp / (f.stem + ".json"))
            time.sleep(0.02)

    def __enter__(self):
        self.t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self.t.join()


def test_round_trip_and_cleanup(tmp_path):
    with FakeEA(tmp_path) as ea:
        b = MT5Bridge(tmp_path, timeout=3)
        assert b.quote("XAUUSDm")["ask"] == 2625.339
        assert b.account()["trade_mode"] == "ACCOUNT_TRADE_MODE_DEMO"
        assert ea.seen == ["quote XAUUSDm", "account"]
        assert b.heartbeat_age() is not None and b.heartbeat_age() < 2
    assert not list((tmp_path / "bridge" / "resp").iterdir())     # answers are consumed


def test_errors_from_the_ea_are_raised(tmp_path):
    with FakeEA(tmp_path):
        with pytest.raises(BridgeError, match="read-only bridge"):
            MT5Bridge(tmp_path, timeout=3).request("buy", "XAUUSDm", "1")


def test_unsafe_arguments_are_refused_before_reaching_mt5(tmp_path):
    b = MT5Bridge(tmp_path, timeout=1)
    for bad in ["XAU USD", "x\nbuy", "../../etc", "a" * 40, ""]:
        with pytest.raises(BridgeError, match="invalid request"):
            b.request("quote", bad)
    with pytest.raises(BridgeError):
        b.rates("XAUUSDm", "M7", 10)
    with pytest.raises(BridgeError):
        b.history(0)


def test_timeout_explains_that_the_ea_is_not_running(tmp_path):
    b = MT5Bridge(tmp_path, timeout=0.3)
    with pytest.raises(BridgeError, match="BridgeEA is not running"):
        b.ping()
    assert not list((tmp_path / "bridge" / "req").iterdir())      # stale request removed


def _rpc(proc, msg):
    proc.stdin.write(json.dumps(msg) + "\n")
    proc.stdin.flush()
    if "id" not in msg:
        return None
    while True:
        line = proc.stdout.readline()
        assert line, proc.stderr.read()
        data = json.loads(line)
        if data.get("id") == msg["id"]:
            return data


def test_mcp_server_speaks_the_protocol_and_is_read_only(tmp_path):
    env = {**os.environ, "MT5_FILES_DIR": str(tmp_path)}
    with FakeEA(tmp_path):
        proc = subprocess.Popen([sys.executable, "-m", "bot.mcp_mt5"], cwd=ROOT, env=env, text=True,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            init = _rpc(proc, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                "protocolVersion": "2025-06-18", "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"}}})
            assert init["result"]["serverInfo"]["name"] == "mt5"
            _rpc(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})
            tools = _rpc(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]
            names = {t["name"] for t in tools}
            assert names == {"mt5_status", "mt5_account", "mt5_quote", "mt5_symbol_spec", "mt5_positions",
                             "mt5_orders", "mt5_history", "mt5_rates"}
            assert all(t["annotations"]["readOnlyHint"] for t in tools)
            assert not any(w in n for n in names for w in ("buy", "sell", "order_send", "close", "modify"))
            call = _rpc(proc, {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                               "params": {"name": "mt5_quote", "arguments": {"symbol": "XAUUSDm"}}})
            assert not call["result"].get("isError")
            assert "2625.339" in json.dumps(call["result"])
        finally:
            proc.kill()
            proc.wait()


# ---------------------------------------------------------------- 2026-11-29 EA fix

def test_a_request_file_that_is_held_after_a_timeout_is_a_bridge_error(tmp_path, monkeypatch):
    """Windows: MT5 or a virus scan holds the .req when Python gives up on it."""
    real = Path.unlink

    def unlink(self, missing_ok=False):
        if self.suffix == ".req":
            raise PermissionError("held")
        return real(self, missing_ok=missing_ok)
    monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises(BridgeError, match="no answer"):
        MT5Bridge(tmp_path, timeout=0.2).request("ping")


@pytest.mark.parametrize("name", ["write_text", "replace", "mkdir"])
def test_a_request_that_cannot_be_written_is_a_bridge_error(tmp_path, monkeypatch, name):
    def fail(self, *a, **k):
        raise PermissionError("held")
    monkeypatch.setattr(Path, name, fail)
    with pytest.raises(BridgeError, match="cannot hand the request"):
        MT5Bridge(tmp_path, timeout=0.2).request("ping")
