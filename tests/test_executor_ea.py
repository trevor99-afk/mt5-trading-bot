"""The real mql5/ExecutorEA.mq5 source, compiled against tests/mql5_sim (simulated broker, real files).

Proves the logic under injected faults. It cannot prove that MT5's own FileOpen/FileMove/OrderSend behave
like the simulator: that needs the pipeline test inside MT5. EA_SOURCE=<file> tests another version."""

import json
import os
import random
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "mql5_sim"))
import build as sim_build  # noqa: E402

from bot.live import pipeline_test  # noqa: E402
from bot.live.open_ledger import OpenLedger  # noqa: E402
from bot.live.trader import MAGIC, ExecClient, LiveTrader  # noqa: E402
from bot.mt5_bridge import BridgeError  # noqa: E402

SOURCE = Path(os.environ.get("EA_SOURCE", ROOT / "mql5" / "ExecutorEA.mq5"))
pytestmark = pytest.mark.skipif(os.name != "nt" or sim_build.vcvars() is None, reason="needs the MSVC build tools")


@pytest.fixture(scope="session")
def exe():
    return sim_build.build(SOURCE)


class World:
    """One MT5 "Files" folder, one simulated broker, any number of EA instances."""

    def __init__(self, exe, tmp):
        self.exe, self.files, self.sim, self.ps = exe, tmp / "Files", tmp / "sim", {}
        self.files.mkdir(), self.sim.mkdir()

    def set(self, name, value=1):
        (self.sim / name).write_text(str(value))

    def clear(self, name):
        (self.sim / name).unlink(missing_ok=True)

    def fault(self, name, value=1):
        self.set(f"fault.{name}", value)

    def no_fault(self, name):
        self.clear(f"fault.{name}")

    def trace(self):
        f = self.sim / "trace.log"
        return f.read_text() if f.exists() else ""

    def start(self, *names, ready=True):
        for n in names:
            before = self.trace().count(f"{n} INIT_")
            self.ps[n] = subprocess.Popen([str(self.exe), str(self.files), str(self.sim), str(n)])
            self.until(lambda: self.trace().count(f"{n} INIT_") > before or self.ps[n].poll() is not None)
        if ready:
            self.until(lambda: (self.files / "exec" / "heartbeat.json").exists())

    def stop(self, *names):
        for n in names or list(self.ps):
            self.set(f"stop.{n}")
        for n in names or list(self.ps):
            try:
                self.ps.pop(n).wait(10)
            finally:
                self.clear(f"stop.{n}")

    def kill(self, *names):
        for n in names or list(self.ps):
            p = self.ps.pop(n)
            p.kill()
            p.wait(10)

    @staticmethod
    def until(cond, seconds=6.0):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if cond():
                return True
            time.sleep(0.01)
        return cond()

    def broker(self):
        f = self.sim / "broker.log"
        for _ in range(50):
            try:
                return [x.split() for x in f.read_text().splitlines()] if f.exists() else []
            except PermissionError:
                time.sleep(0.01)
        raise AssertionError("broker.log unreadable")

    def orders(self, sid=None):
        return [x for x in self.broker() if x[0] == "open" and (sid is None or x[2].startswith(f"b:{sid}:"))]

    def open_positions(self):
        closed = {x[1] for x in self.broker() if x[0] == "close"}
        return [x for x in self.orders() if x[1] not in closed]

    # ---- raw requests, as any client would write them
    def req(self, *parts):
        rid = uuid.uuid4().hex
        d = self.files / "exec" / "req"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{rid}.tmp").write_text(" ".join(str(p) for p in parts) + "\n")
        (d / f"{rid}.tmp").replace(d / f"{rid}.req")
        return rid

    def open_req(self, sid, hold=300, expiry=30):
        now = int(time.time())
        return self.req("open", sid, "BTCUSDm", "buy", "0.01", "59000.00", "0.00", now + expiry, now + hold)

    def answer(self, rid, seconds=6.0):
        f = self.files / "exec" / "resp" / f"{rid}.json"
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            try:
                return json.loads(f.read_text())
            except (OSError, ValueError):
                time.sleep(0.01)
        return None

    def client(self, timeout=4.0):
        return ExecClient(self.files, timeout)


@pytest.fixture
def w(exe, tmp_path):
    world = World(exe, tmp_path)
    yield world
    for p in world.ps.values():
        p.kill()
        p.wait(10)


def open_args(sid, hold=300, expiry=30):
    now = int(time.time())
    return ["open", sid, "BTCUSDm", "buy", "0.01", "59000.00", "0.00", now + expiry, now + hold]


# ------------------------------------------------------------------ normal operation
def test_open_close_and_settle(w):
    w.start(0)
    c = w.client()
    r = c.send(*open_args("a1"))
    assert r["ok"] and r["fill_price"] == 60006.0 and len(w.orders("a1")) == 1
    s = c.send("settle", "a1")
    assert s["ok"] and s["position"] == r["order"] and s["deals"] == 1 and s["sent"] is True
    assert c.send("close", "x1", r["order"])["ok"] and not w.open_positions()
    assert c.send("settle", "a1")["position"] == 0
    assert c.send(*open_args("a1"))["error"].startswith("duplicate id")
    assert not list((w.files / "exec" / "claimed").iterdir()) and not list((w.files / "exec" / "req").iterdir())


def test_refuses_a_real_account(w):
    w.set("real_account")
    w.start(0, ready=False)
    assert w.ps[0].wait(5) == 3 and not (w.files / "exec" / "heartbeat.json").exists()


def test_deadline_is_enforced(w):
    w.start(0)
    assert w.client().send(*open_args("d1", hold=2))["ok"]
    assert w.until(lambda: not w.open_positions(), 5)


@pytest.mark.parametrize("fault", ["close_placed", "close_partial"])
def test_a_close_that_is_only_placed_or_partial_is_not_reported_as_closed(w, fault):
    """External review, 2026-11-30: PLACED is not an executed order."""
    w.start(0)
    c = w.client()
    r = c.send(*open_args("z1"))
    w.fault(fault)
    x = c.send("close", "z2", r["order"])
    assert x["ok"] is False and "not closed" in x["error"] and w.open_positions()
    assert c.send("closeall", "z3")["closed"] == 0
    w.no_fault(fault)
    assert c.send("close", "z4", r["order"])["ok"] and not w.open_positions()


def test_an_open_that_is_only_placed_says_so_and_is_cancelled_at_its_deadline(w):
    w.start(0)
    w.fault("open_placed")
    r = w.client().send(*open_args("z5", hold=3))
    assert r["ok"] and r["placed_only"] is True and r["fill_price"] == 0 and not w.orders()
    assert w.client().send("settle", "z5")["pending"] == 1
    assert w.until(lambda: (w.sim / "orders.txt").read_text().strip() == "", 8)


# ------------------------------------------------------------------ one request, one order
@pytest.mark.parametrize("a,b", [(150, 400), (400, 150), (200, 200)])
def test_two_instances_never_execute_one_request_twice(w, a, b):
    for f in ("before_delete_req", "before_claim"):              # widen the race of the old and the new code
        w.fault(f"{f}.0", a), w.fault(f"{f}.1", b)
    w.start(0, 1)
    rid = w.open_req("s1")
    ans = w.answer(rid)
    time.sleep(0.8)
    assert len(w.orders("s1")) == 1 and ans["ok"] is True
    assert w.answer(rid)["ok"] is True                            # and the answer was not overwritten later


def test_many_requests_and_three_instances_with_random_delays(w):
    rnd = random.Random(7)
    for i in range(3):
        w.fault(f"after_list.{i}", rnd.randint(0, 25)), w.fault(f"before_claim.{i}", rnd.randint(0, 25))
    w.start(0, 1, 2)
    c = w.client()
    for i in range(25):
        r = c.send(*open_args(f"m{i}"))
        assert r["ok"], r
        assert c.send("close", f"c{i}", r["order"])["ok"]
    assert [len(w.orders(f"m{i}")) for i in range(25)] == [1] * 25


@pytest.mark.parametrize("take_over", ["stop", "kill"])
def test_claim_race_is_safe_even_without_the_instance_lock(w, take_over):
    """Second barrier on its own: a copy of the request that reappears is never executed again."""
    w.start(0)
    rid = w.open_req("r1")
    assert w.answer(rid)["ok"]
    w.fault("delete_claim")
    rid = w.open_req("r2")
    assert w.answer(rid)["ok"]
    (w.files / "exec" / "req" / f"{rid}.req").write_text(" ".join(str(x) for x in open_args("r3")))
    getattr(w, take_over)(0)
    w.start(1)
    time.sleep(0.3)
    assert len(w.orders()) == 2 and not w.orders("r3")            # same request id: its tombstone blocks it


def test_a_request_that_cannot_be_removed_is_executed_once_and_keeps_its_answer(w):
    w.fault("delete_req"), w.fault("claim_copies"), w.fault("delete_claim")
    w.start(0)
    rid = w.open_req("s2")
    assert w.answer(rid)["ok"] is True
    time.sleep(0.5)
    assert len(w.orders("s2")) == 1 and w.answer(rid)["ok"] is True


def test_a_move_that_leaves_the_original_behind_executes_once(w):
    w.fault("claim_copies")
    w.start(0)
    rid = w.open_req("s3")
    assert w.answer(rid)["ok"] is True
    time.sleep(0.4)
    assert len(w.orders("s3")) == 1 and w.answer(rid)["ok"] is True
    (w.files / "exec" / "req" / f"{rid}.req").unlink()


def test_no_claim_no_execution(w):
    w.fault("claim")
    w.start(0)
    rid = w.open_req("s4", expiry=1)
    assert w.answer(rid, 1.0) is None and not w.orders()
    time.sleep(1.5)
    w.no_fault("claim")                                           # claimable again, but by now expired
    assert "expired" in w.answer(rid)["error"] and not w.orders()


def test_claimed_but_unreadable_is_never_executed(w):
    w.fault("open_claim")
    w.start(0)
    rid = w.open_req("s5")
    assert w.answer(rid)["ok"] is False
    w.no_fault("open_claim")
    w.stop(0)
    w.start(0)
    time.sleep(0.3)
    assert not w.orders()


def test_an_existing_answer_is_never_replaced(w):
    w.start(0)
    rid = uuid.uuid4().hex
    (w.files / "exec" / "resp" / f"{rid}.json").write_text('{"id":"z","ok":true,"mark":1}')
    (w.files / "exec" / "req" / f"{rid}.req").write_text("close z 123\n")
    time.sleep(0.5)
    assert w.answer(rid) == {"id": "z", "ok": True, "mark": 1}


# ------------------------------------------------------------------ used ids
def test_unreadable_used_ids_stop_everything_until_readable(w):
    w.start(0)
    assert w.answer(w.open_req("u1"))["ok"]
    w.stop(0)
    w.fault("open_done")                                          # e.g. a virus scan at start-up
    w.start(0, ready=False)
    rid = w.open_req("u1")
    assert w.answer(rid, 1.0) is None and len(w.orders()) == 1
    assert not (w.files / "exec" / "heartbeat.json").exists()     # so Python will not send either
    w.no_fault("open_done")
    assert "duplicate" in w.answer(rid)["error"] and len(w.orders()) == 1


@pytest.mark.parametrize("fault", ["open_done", "short_write"])
def test_an_id_that_cannot_be_saved_is_not_executed(w, fault):
    w.start(0)
    w.fault(fault)
    w.open_req("u2")
    time.sleep(0.5)
    w.no_fault(fault)
    assert not w.orders()


def test_deleted_used_ids_file_does_not_allow_a_second_order(w):
    w.start(0)
    assert w.answer(w.open_req("u3"))["ok"]
    w.stop(0)
    (w.files / "exec" / "done.txt").unlink()
    w.start(0)
    assert "MT5 already has this order" in w.answer(w.open_req("u3"))["error"] and len(w.orders()) == 1


def test_torn_last_line_does_not_swallow_the_next_id(w):
    w.start(0)
    w.stop(0)
    (w.files / "exec" / "done.txt").write_bytes(b"abc\r\nto")
    w.start(0)
    assert w.answer(w.open_req("u4"))["ok"]
    w.stop(0)
    assert {"abc", "to", "u4", "u4!"} <= set((w.files / "exec" / "done.txt").read_text().split())


@pytest.mark.parametrize("name", ["disconnected", "fault.history"])
def test_no_open_while_mt5_cannot_be_searched(w, name):
    w.start(0)
    w.set(name)
    assert "unavailable" in w.answer(w.open_req("u5"))["error"] and not w.orders()


def test_a_pending_order_with_this_id_blocks_and_is_reported(w):
    (w.sim / "orders.txt").write_text(f"900 {MAGIC} b:u6:{int(time.time()) + 300} {int(time.time())}\n")
    w.start(0)
    assert "MT5 already has this order" in w.answer(w.open_req("u6"))["error"] and not w.orders()
    s = w.client().send("settle", "u6")
    assert s["ok"] and s["pending"] == 1 and s["position"] == 0


def test_other_ids_and_other_programs_do_not_count(w):
    (w.sim / "broker.log").write_text(f"open 1 b:u7x:9999999999 {MAGIC} 1.0 t\nopen 2 b:u7:9999999999 555 1.0 t\n")
    w.start(0)
    s = w.client().send("settle", "u7")
    assert s["ok"] and (s["position"], s["pending"], s["deals"]) == (0, 0, 0)


# ------------------------------------------------------------------ instances
def test_only_the_active_instance_owns_the_heartbeat(w):
    w.start(0)
    w.start(1)
    hb = w.files / "exec" / "heartbeat.json"
    assert json.loads(hb.read_text())["protocol"] == 2
    w.stop(1)
    assert hb.exists()                                            # the waiting one must not remove it
    w.stop(0)
    assert not hb.exists()


@pytest.mark.parametrize("how", ["stop", "kill"])
def test_waiting_instance_takes_over_and_knows_the_used_ids(w, how):
    w.start(0)
    w.start(1)
    assert w.answer(w.open_req("t1"))["ok"]
    getattr(w, how)(0)
    assert "duplicate" in w.answer(w.open_req("t1"))["error"]
    assert w.answer(w.open_req("t2"))["ok"] and len(w.orders()) == 2
    assert "1 PRINT ExecutorEA: now executing requests" in w.trace()


def test_waiting_instance_still_enforces_deadlines(w):
    w.start(0)
    w.start(1)
    assert w.answer(w.open_req("t3", hold=2))["ok"]
    w.set("freeze.0")
    assert w.until(lambda: not w.open_positions(), 6)
    assert [x[2] for x in w.broker() if x[0] == "close"] == ["1"]


# ------------------------------------------------------------------ crashes at every step, then restart + settle
def crash(w, where, sid="k1"):
    w.start(0)
    w.fault(f"crash_{where}")
    w.open_req(sid)
    assert w.ps.pop(0).wait(6) == 77
    w.no_fault(f"crash_{where}")
    w.start(0)
    time.sleep(0.2)                                               # a restart must not execute anything by itself
    return w.client()


@pytest.mark.parametrize("where,orders,sent", [("after_claim", 0, False), ("before_send", 0, True), ("after_send", 1, True)])
def test_crash_then_restart_never_executes_again_and_settle_tells_the_truth(w, where, orders, sent):
    c = crash(w, where)
    assert len(w.orders()) == orders
    s = c.send("settle", "k1")
    assert s["ok"] and s["sent"] is sent and bool(s["position"]) == bool(orders) and s["deals"] == orders
    assert "duplicate" in w.answer(w.open_req("k1"))["error"] and len(w.orders()) == orders


@pytest.mark.parametrize("fault", ["open_resp", "move_resp"])
def test_lost_answer_is_settled_as_open(w, fault):
    w.start(0)
    w.fault(fault)
    r = w.client(timeout=1.0).send(*open_args("k2"))
    assert r["ok"] is False and not r.get("not_sent")
    w.no_fault(fault)
    w.stop(0)
    w.start(0)
    assert len(w.orders("k2")) == 1 and w.client().send("settle", "k2")["position"] > 0


def test_settle_before_the_open_arrives_burns_the_id(w):
    w.start(0)
    s = w.client().send("settle", "k3")
    assert s["ok"] and s["was_used"] is False and s["sent"] is False
    assert "duplicate" in w.answer(w.open_req("k3"))["error"] and not w.orders()


@pytest.mark.parametrize("name", ["disconnected", "fault.history"])
def test_settle_fails_when_mt5_cannot_be_searched(w, name):
    w.start(0)
    w.set(name)
    assert w.client().send("settle", "k4")["ok"] is False


def test_settle_fails_if_the_id_cannot_be_burned(w):
    w.start(0)
    w.fault("open_done")
    assert w.client().send("settle", "k5")["ok"] is False


# ------------------------------------------------------------------ order client
def test_one_program_at_a_time(w):
    w.start(0)
    a, b = w.client(), w.client()
    assert a.send(*open_args("c1"))["ok"]
    r = b.send(*open_args("c2"))
    assert r["not_sent"] is True and "another program" in r["error"] and len(w.orders()) == 1
    assert b.send("closeall", "c3")["ok"] and not w.open_positions()       # closing is never held back
    a.release_orders()
    assert b.send(*open_args("c4"))["ok"]


def test_a_stopped_executor_gets_no_order(w):
    w.start(0)
    w.kill(0)
    hb = w.files / "exec" / "heartbeat.json"
    t = time.time() - 60
    os.utime(hb, (t, t))
    r = w.client().send(*open_args("c5"))
    assert r["not_sent"] is True and not list((w.files / "exec" / "req").iterdir())


# ------------------------------------------------------------------ the trader on the real EA
class SimBridge:
    """BridgeEA's answers, computed from the simulated broker."""

    def __init__(self, w, start=None):
        self.w, self.down, self.start = w, False, start

    def _check(self):
        if self.down:
            raise BridgeError("no answer to 'positions' within 10s")

    def account(self):
        self._check()
        return {"trade_mode": "ACCOUNT_TRADE_MODE_DEMO", "currency": "USD", "equity": 10_000.0, "server": "SIM"}

    def ping(self):
        return {"server_gmt_offset_minutes": 0}

    def spec(self, sym):
        return {"contract_size": 1.0, "digits": 2, "point": 0.01, "volume_min": 0.01, "volume_step": 0.01,
                "volume_max": 200.0, "profit_currency": "USD", "margin_currency": "USD"}

    def positions(self):
        self._check()
        return {"positions": [{"ticket": int(x[1]), "symbol": "BTCUSDm", "type": "buy", "volume": 0.01, "price_open": 60006.0,
                               "sl": float(x[4]), "tp": 0.0, "magic": int(x[3]), "comment": x[2]}
                              for x in self.w.open_positions()]}

    def orders(self):
        self._check()
        return {"orders": []}

    def quote(self, sym):
        return {"bid": 60000.0, "ask": 60006.0, "spread": 6.0, "time_msc": int(time.time() * 1000)}

    def history(self, days):
        return {"deals": [{"position_id": int(x[1]), "profit": -0.06, "commission": 0.0, "swap": 0.0} for x in self.w.orders()]}


def make_trader(w, tmp, timeout=1.0):
    from test_live_trader import OneSignal, T
    from bot.config import load_settings
    lt = LiveTrader(OneSignal(), ["BTCUSDm"], load_settings(), SimBridge(w), w.client(timeout), state_dir=tmp / "state",
                    clock=lambda: T("2025-01-15 15:00:05"))
    return lt


def begin(lt, sid):
    """What execute() does around send(), on the real clock."""
    now = time.time()
    lt.ledger.begin(sid, "BTCUSDm", now + 1, now)
    return lt.exec.send(*open_args(sid, expiry=1))


@pytest.mark.parametrize("where,outcome", [("after_send", "open"), ("after_claim", "never_sent")])
def test_trader_settles_a_crash_after_both_sides_restart(w, tmp_path, where, outcome):
    lt = make_trader(w, tmp_path)
    w.start(0)
    w.fault(f"crash_{where}")
    assert begin(lt, "e1")["ok"] is False
    w.ps.pop(0).wait(6)
    w.no_fault(f"crash_{where}")
    lt.close(), lt.exec.release_orders()                          # the bot restarts too
    lt = make_trader(w, tmp_path)
    assert lt.ledger.record["sid"] == "e1" and not lt.settle_unresolved()     # EA still off: stays blocked
    w.start(0)
    lt.clock = lambda: pd.Timestamp.now(tz="UTC")                 # the simulated EA runs on the real clock
    time.sleep(1.2)
    assert lt.settle_unresolved() and lt.ledger.record is None
    assert json.loads((tmp_path / "state" / "live_log.jsonl").read_text().splitlines()[-1])["outcome"] == outcome
    assert len(w.orders("e1")) == (1 if outcome == "open" else 0)
    lt.close()


def test_order_in_flight_stays_unresolved_until_the_horizon(w, tmp_path):
    """Handed to the broker, MT5 shows nothing yet: no entry for HORIZON_S, then two clean lookups."""
    w.start(0)
    w.set("fault.crash_before_send")
    c = w.client(timeout=1.0)
    led = OpenLedger(tmp_path)
    led.begin("e2", "BTCUSDm", time.time() + 1, time.time())
    c.send(*open_args("e2"))
    w.ps.pop(0).wait(6)
    w.clear("fault.crash_before_send")
    w.start(0)
    t = led.record["sent_at"]
    assert led.settle(c, t + 599)[0] is None
    assert led.settle(c, t + 601)[0] is None                      # second lookup too soon after the first
    assert led.settle(c, t + 660)[0] == "not_found"


# ------------------------------------------------------------------ the pipeline test on the real EA
@pytest.fixture
def pt(monkeypatch, w, tmp_path):
    monkeypatch.setattr(pipeline_test, "HOLD_S", 3)
    monkeypatch.setattr(pipeline_test, "EXPIRY_S", 1)
    monkeypatch.setattr(pipeline_test, "POLL_S", 0.1)
    monkeypatch.setattr(pipeline_test, "HORIZON_S", -100)
    monkeypatch.setattr(pipeline_test, "CLOSE_GRACE_S", 8)
    monkeypatch.setattr(pipeline_test, "LOOKUP_GAP_S", -15)
    br = SimBridge(w)

    def go(timeout=1.5):
        code = pipeline_test.main(["--symbol", "BTCUSDm", "--sl-dist", "300", "--max-spread", "25"], b=br,
                                  ex=w.client(timeout), state_dir=tmp_path / "state", sleep=lambda s: time.sleep(min(s, 0.2)))
        return code, json.loads((tmp_path / "state" / "pipeline_test_BTCUSDm.json").read_text())
    go.br, go.state = br, tmp_path / "state"
    return go


def test_pipeline_pass(w, pt):
    w.start(0)
    code, out = pt()
    assert code == 0 and out["result"] == "PASS" and out["checks"]["executed_exactly_once"] is True
    assert len(w.orders()) == 1 and not w.open_positions() and not (pt.state / "unresolved_open.json").exists()


def background(*steps):
    th = threading.Thread(target=lambda: [step() for step in steps], daemon=True)
    th.start()
    return th


@pytest.mark.parametrize("fault", ["move_resp", "send_timeout"])
def test_pipeline_lost_or_false_failure_answer_is_followed_to_the_end(w, pt, fault):
    """The order WAS executed, but Python hears nothing / "Request timed out"."""
    w.start(0)
    w.fault(fault)
    th = background(lambda: w.until(w.orders, 10), lambda: time.sleep(1.8), lambda: w.no_fault(fault))
    code, out = pt()
    th.join()
    assert code == 1 and out["checks"]["order_accepted"] is False and out["outcome"] == "closed"
    assert out["checks"]["position_found"] and out["checks"]["ea_closed_at_deadline"] and not w.open_positions()
    assert len(w.orders()) == 1


def test_pipeline_algo_trading_off_sends_nothing(w, pt):
    w.set("algo_off")
    w.start(0)
    code, out = pt()
    assert code == 2 and "Algo Trading is off" in out["result"] and "open" not in out and not w.orders()


def test_pipeline_refused_order_is_reported_only_when_proven(w, pt):
    w.set("time_offset", 100)                                     # the EA sees the order as expired
    w.start(0)
    code, out = pt()
    assert code == 1 and out["outcome"] == "never_sent" and not w.orders()


def test_pipeline_placed_but_never_filled_is_a_fail(w, pt, monkeypatch):
    monkeypatch.setattr("bot.live.open_ledger.HORIZON_S", 4)
    monkeypatch.setattr("bot.live.open_ledger.LOOKUP_GAP_S", 0.5)
    w.start(0)
    w.fault("open_placed")
    code, out = pt()
    assert code == 1 and out["outcome"] == "not_found" and not w.orders()


def test_pipeline_unknown_outcome_blocks_the_next_run(w, pt):
    w.start(0)
    w.fault("crash_after_send")
    code, out = pt()                                              # EA dead: nobody can tell
    assert code == 4 and out["result"].startswith("UNKNOWN") and len(w.orders()) == 1
    w.ps.clear()
    w.no_fault("crash_after_send")
    w.set("hide_positions")                                       # MT5 restarted, positions not loaded yet
    w.start(0)
    w.set("fault.history")
    code, out = pt()
    assert code == 2 and "earlier order" in out["result"] and len(w.orders()) == 1
    w.clear("hide_positions"), w.clear("fault.history")
    assert w.until(lambda: not w.open_positions(), 8)             # its deadline
    code, out = pt()                                              # proven closed: may run again
    assert code == 0 and len(w.orders()) == 2


def test_pipeline_bridge_outage_is_not_read_as_flat(w, pt):
    w.start(0)
    th = background(lambda: w.until(w.orders, 10), lambda: setattr(pt.br, "down", True), lambda: time.sleep(1.5),
                    lambda: setattr(pt.br, "down", False))
    code, out = pt()
    th.join()
    assert out["outcome"] == "closed" and out["checks"]["executed_exactly_once"] and len(w.orders()) == 1
    assert out["closed_seconds_after_deadline"] >= -1             # not "closed" when BridgeEA went silent


def test_pipeline_refuses_existing_exposure_second_program_and_old_ea(w, pt):
    w.start(0)
    assert w.answer(w.open_req("p1", hold=60))["ok"]
    assert pt()[0] == 2 and len(w.orders()) == 1
    other = w.client()
    other.send("closeall", "p2")
    assert other.acquire_orders()
    code, out = pt()
    assert code == 2 and "another program" in out["result"]
    other.release_orders()
    w.stop(0)
    (w.files / "exec" / "heartbeat.json").write_text(json.dumps({"demo": True, "algo_trading": True, "magic": MAGIC}))
    code, out = pt()
    assert code == 2 and "old version" in out["result"] and len(w.orders()) == 1


def test_pipeline_detects_two_positions_for_one_order(w, pt, monkeypatch):
    w.start(0)
    real = ExecClient.send

    def send(self, *parts):
        r = real(self, *parts)
        if parts[0] == "open" and r.get("ok"):                    # as if a second, unfixed EA had filled it too
            line = w.orders()[0]
            with (w.sim / "broker.log").open("a") as f:
                f.write(" ".join(["open", "7777", *line[2:]]) + "\n")
        return r
    monkeypatch.setattr(ExecClient, "send", send)
    code, out = pt()
    assert code == 1 and out["checks"]["only_one_position"] is False and out["checks"]["executed_exactly_once"] is False


@pytest.mark.parametrize("key,value,check", [("sl", 59000.0, "stop_loss_set"), ("volume", 0.02, "volume_ok")])
def test_pipeline_checks_the_position(w, pt, monkeypatch, key, value, check):
    w.start(0)
    real = pt.br.positions
    monkeypatch.setattr(pt.br, "positions", lambda: {"positions": [{**x, key: value} for x in real()["positions"]]})
    code, out = pt()
    assert code == 1 and out["checks"][check] is False and check in out["result"]


def test_pipeline_fails_if_the_position_ends_before_the_deadline(w, pt, monkeypatch):
    monkeypatch.setattr(pipeline_test, "HOLD_S", 10)
    w.start(0)

    def close_it():
        with (w.sim / "broker.log").open("a") as f:
            f.write("close 5000 t\n")
    th = background(lambda: w.until(w.orders, 10), lambda: time.sleep(1.2), close_it)
    code, out = pt()
    th.join()
    assert code == 1 and out["outcome"] == "closed" and out["checks"]["ea_closed_at_deadline"] is False


def test_pipeline_fails_if_something_of_the_bot_is_left(w, pt):
    w.start(0)

    def other_position():
        with (w.sim / "broker.log").open("a") as f:
            f.write(f"open 6000 b:zz:{int(time.time()) + 600} {MAGIC} 1.0 t\n")
    th = background(lambda: w.until(w.orders, 10), other_position)
    code, out = pt()
    th.join()
    assert code == 1 and out["checks"]["flat_afterwards"] is False


def test_pipeline_refuses_a_real_account(w, pt, monkeypatch):
    w.start(0)
    monkeypatch.setattr(pt.br, "account", lambda: {"trade_mode": "ACCOUNT_TRADE_MODE_REAL"})
    assert pt()[0] == 2 and not w.orders()


def test_pipeline_checks_everything_again_after_waiting_for_the_market(w, pt, monkeypatch):
    w.start(0)
    real, n = pt.br.quote, []

    def quote(sym):
        n.append(1)
        if len(n) == 1:
            assert w.answer(w.open_req("p9", hold=60))["ok"]      # exposure appears while it waits
            return {**real(sym), "spread": 99.0}
        return real(sym)
    monkeypatch.setattr(pt.br, "quote", quote)
    assert pt()[0] == 2 and len(w.orders()) == 1


def test_pipeline_not_sent_leaves_no_record(w, pt, monkeypatch):
    w.start(0)
    monkeypatch.setattr(ExecClient, "send", lambda self, *a: {"ok": False, "not_sent": True, "error": "not sent: x"})
    code, out = pt()
    assert code == 2 and not (pt.state / "unresolved_open.json").exists()


def test_pipeline_crash_still_writes_the_result(w, pt, monkeypatch):
    w.start(0)
    monkeypatch.setattr(pipeline_test, "follow", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    code, out = pt()
    assert code == 4 and out["result"].startswith("UNKNOWN") and "KeyboardInterrupt" in out["error"]
    assert (pt.state / "unresolved_open.json").exists()


def test_pipeline_not_started_if_the_record_cannot_be_written(w, pt, monkeypatch):
    w.start(0)
    monkeypatch.setattr("bot.live.open_ledger.os.replace", lambda *a: (_ for _ in ()).throw(PermissionError("held")))
    code, out = pt()
    assert code == 2 and "nothing was sent" in out["result"] and not w.orders()
