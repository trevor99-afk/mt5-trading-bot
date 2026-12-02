"""Paper bot: it must be unable to send an order, whatever happens, and must say plainly what it does."""

import ast
import importlib.util
from pathlib import Path

import pytest
from test_scalper import MAGIC, Bridge, Clk, rising

from bot.config import load_settings
from bot.mt5_bridge import BridgeError

PATH = Path(__file__).resolve().parents[1] / "scripts" / "paper_bot.py"
_spec = importlib.util.spec_from_file_location("paper_bot", PATH)
paper = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(paper)


def make(tmp_path):
    clk = Clk()
    br = Bridge(clk)
    sc = paper.PaperScalper(load_settings(), br, paper.NoOrders(), symbol="XAUUSDm", state_dir=tmp_path, dry_run=True,
                            clock=clk.now, mono=clk.mono, overrides={"warmup_s": 10})
    br.mid = rising
    return sc, br, clk


def run(sc, clk, minutes):
    return sc.run(minutes=minutes, sleep=lambda s: setattr(clk, "t", clk.t + max(s, 0.01)))


def test_any_use_of_the_order_connection_raises():
    for use in (lambda n: n.send("open"), lambda n: n.status(), lambda n: n.request("close"), lambda n: n.req_dir):
        with pytest.raises(paper.OrderAttempt):
            use(paper.NoOrders())


def test_the_paper_bot_never_imports_the_order_client():
    tree = ast.parse(PATH.read_text(encoding="utf-8"))
    names = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    assert "ExecClient" not in names and "ExecClient" not in {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}


def test_a_full_paper_session_trades_and_reports_in_plain_words(tmp_path, capsys):
    sc, br, clk = make(tmp_path)
    assert run(sc, clk, 2) == 0                                          # any order attempt would raise
    out = capsys.readouterr().out
    assert sc.stats["trades"] > 1 and sc.trade is None
    assert "PAPER ONLY" in out and "paper BUY" in out and "paper close" in out and "average" in out and "{" not in out
    assert (tmp_path / "dry-run" / "scalper_log.jsonl").exists() and not (tmp_path / "risk.json").exists()


@pytest.mark.parametrize("equity", [489.0, 440.0])                        # daily limit, kill switch
def test_limits_with_open_bot_positions_send_nothing(tmp_path, equity):
    sc, br, clk = make(tmp_path)
    run(sc, clk, 0.5)
    br.pos = [{"ticket": 5, "symbol": "XAUUSDm", "volume": 0.01, "price_open": 2625, "magic": MAGIC,
               "comment": "b:s0123456789abcd:1736953213"}]
    br.equity = equity
    run(sc, clk, 1)
    assert sc.risk.state.day_blocked or sc.risk.state.killed


def test_a_crash_mid_trade_sends_nothing(tmp_path):
    sc, br, clk = make(tmp_path)
    real = br.quote

    def quote(sym):
        if sc.trade is not None:
            raise ValueError("unexpected data")
        return real(sym)
    br.quote = quote
    with pytest.raises(ValueError):                                       # not OrderAttempt
        run(sc, clk, 5)


class Hb:
    def __init__(self, ages):
        self.ages = list(ages)

    def heartbeat_age(self):
        return self.ages.pop(0) if len(self.ages) > 1 else self.ages[0]


def test_waits_for_mt5_then_starts(capsys):
    assert paper.wait_for_bridge(Hb([None, 3600.0, 1.0]), 1, sleep=lambda s: None)
    assert "Open MetaTrader 5" in capsys.readouterr().out


def test_without_mt5_it_says_so_and_starts_nothing(tmp_path, capsys):
    assert paper.main(["--wait", "0"], bridge=Hb([None]), state_dir=tmp_path) == 2
    assert "Nothing was started" in capsys.readouterr().out and list(tmp_path.iterdir()) == []


def test_refuses_a_real_account_with_a_plain_message(tmp_path, capsys):
    br = Bridge(Clk(), mode="ACCOUNT_TRADE_MODE_REAL")
    br.heartbeat_age = lambda: 1.0
    assert paper.main([], bridge=br, state_dir=tmp_path) == 2
    assert "not DEMO" in capsys.readouterr().out


def test_no_trades_is_reported_as_no_result_not_as_zero_profit():
    assert "no result yet" in paper.describe("stop", {"trades": 0, "wins": 0, "pnl_usd": 0.0, "unknown_exit": 0})


def test_main_always_starts_in_paper_mode_without_an_order_connection(tmp_path, monkeypatch):
    seen = {}

    class Spy(paper.PaperScalper):
        def run(self, minutes=None, sleep=None):
            seen.update(dry_run=self.dry_run, exec=type(self.exec), minutes=minutes)
            return 0
    monkeypatch.setattr(paper, "PaperScalper", Spy)
    br = Bridge(Clk())
    br.heartbeat_age = lambda: 1.0
    assert paper.main(["--minutes", "5"], bridge=br, state_dir=tmp_path) == 0
    assert seen == {"dry_run": True, "exec": paper.NoOrders, "minutes": 5.0}


def freeze_closing_quotes(sc, br, clk, seconds, fail):
    """While a paper trade is open, quotes take `seconds` and then fail or arrive late."""
    real = br.quote

    def quote(sym):
        if sc.trade is not None:
            clk.t += seconds
            if fail:
                raise BridgeError("no answer to 'quote'")
        return real(sym)
    br.quote = quote


@pytest.mark.parametrize("seconds,fail", [(10.0, False), (10.0, True), (0.1, True)])
def test_a_late_closing_price_or_none_is_never_counted_as_a_result(tmp_path, capsys, seconds, fail):
    sc, br, clk = make(tmp_path)
    freeze_closing_quotes(sc, br, clk, seconds, fail)
    assert run(sc, clk, 2) == 0                                          # ends on time, nothing hangs
    out = capsys.readouterr().out
    assert sc.stats["unknown_exit"] >= 1 and sc.stats["pnl_usd"] == 0 and sc.stats["wins"] == 0
    assert "not counted" in out and "no result yet" in out
    assert "ExecutorEA" not in out and "still be open" not in out


def test_a_normal_close_delay_still_counts(tmp_path):
    sc, br, clk = make(tmp_path)
    freeze_closing_quotes(sc, br, clk, 0.25, False)
    run(sc, clk, 2)
    assert sc.stats["trades"] >= 1 and sc.stats["unknown_exit"] == 0


def test_summary_counts_only_measured_trades():
    line = paper.describe("stop", {"trades": 5, "wins": 2, "pnl_usd": -0.8, "unknown_exit": 1})
    assert "4 paper trades" in line and "(50%)" in line and "-$0.20 per trade" in line and "1 not counted" in line


def test_only_dollar_symbols_can_be_chosen(tmp_path, capsys):
    for bad in ("USDJPYm", "BAD/SYMBOL"):
        with pytest.raises(SystemExit):
            paper.main(["--symbol", bad], bridge=Hb([1.0]), state_dir=tmp_path)
    assert "invalid choice" in capsys.readouterr().err


def test_the_bat_passes_no_arguments_through_a_shell():
    assert "%*" not in (PATH.parents[1] / "START-PAPER-BOT.bat").read_text()
    gold = (PATH.parents[1] / "START-PAPER-BOT-GOLD.bat").read_text()
    assert "%*" not in gold and gold.count("paper_bot.py") == 1 and "--symbol XAUUSDm" in gold


def test_gold_and_bitcoin_run_side_by_side_with_separate_state(tmp_path, monkeypatch):
    monkeypatch.setattr(paper, "STATE_DIR", tmp_path)
    dirs = {}

    class Spy(paper.PaperScalper):
        def run(self, minutes=None, sleep=None):
            dirs[self.symbol] = (self.state_dir, self.dry_run, type(self.exec))
            if self.symbol == "BTCUSDm":                                 # gold starts while Bitcoin is running
                assert paper.main(["--symbol", "XAUUSDm"], bridge=br, settings=load_settings()) == 0
            return 0
    monkeypatch.setattr(paper, "PaperScalper", Spy)
    br = Bridge(Clk())
    br.heartbeat_age = lambda: 1.0
    assert paper.main([], bridge=br, settings=load_settings()) == 0
    assert dirs["BTCUSDm"][0] != dirs["XAUUSDm"][0]
    assert all(dry is True and ex is paper.NoOrders for _, dry, ex in dirs.values())


def test_spam_trades_one_after_another_without_a_daily_maximum_and_without_orders(tmp_path):
    clk = Clk()
    br = Bridge(clk)
    br.mid = lambda t: 2625.0 + 0.001 * (int(t) % 7)                      # far too small for the normal rule
    sc = paper.PaperScalper(load_settings(), br, paper.NoOrders(), symbol="XAUUSDm", state_dir=tmp_path, dry_run=True,
                            clock=clk.now, mono=clk.mono, overrides=paper.SPAM)
    run(sc, clk, 10)
    assert sc.stats["trades"] > 200 and sc.risk.state.trades_today > 100  # any order attempt would have raised
    assert sc.stats["trades"] - sc.stats["unknown_exit"] > 200


def test_without_spam_the_same_prices_give_no_trades(tmp_path):
    sc, br, clk = make(tmp_path)
    br.mid = lambda t: 2625.0 + 0.001 * (int(t) % 7)
    run(sc, clk, 10)
    assert sc.stats["trades"] == 0


@pytest.mark.parametrize("args,spam", [([], False), (["--spam"], True)])
def test_spam_is_used_only_when_asked_and_keeps_its_own_state(tmp_path, monkeypatch, args, spam):
    monkeypatch.setattr(paper, "STATE_DIR", tmp_path)
    seen = {}

    class Spy(paper.PaperScalper):
        def run(self, minutes=None, sleep=None):
            seen.update(dry=self.dry_run, ex=type(self.exec), n=self.cfg["max_trades_per_day"], d=self.state_dir)
            return 0
    monkeypatch.setattr(paper, "PaperScalper", Spy)
    br = Bridge(Clk())
    br.heartbeat_age = lambda: 1.0
    assert paper.main(args, bridge=br, settings=load_settings()) == 0
    assert seen["dry"] is True and seen["ex"] is paper.NoOrders
    assert (seen["n"] > 100) is spam and ("spam" in str(seen["d"].relative_to(tmp_path))) is spam


def test_the_live_scalper_has_no_spam_option(capsys):
    from bot.live import scalper
    with pytest.raises(SystemExit):
        scalper.main(["--spam"])
    assert "unrecognized arguments" in capsys.readouterr().err
    cfg = load_settings()["scalper"]
    assert cfg["max_trades_per_day"] == 100 and cfg["cooldown_s"] == 5.0 and cfg["k_spread"] == 2.0


def test_spam_launchers_start_the_paper_program_only():
    for name, sym in (("BITCOIN", "BTCUSDm"), ("GOLD", "XAUUSDm")):
        text = (PATH.parents[1] / f"START-PAPER-SPAM-{name}.bat").read_text()
        assert "%*" not in text and text.count("paper_bot.py") == 1 and f"--symbol {sym} --spam" in text
        assert "bot.live" not in text


def test_a_busy_state_or_log_file_does_not_end_a_paper_run(tmp_path, monkeypatch, capsys):
    sc, br, clk = make(tmp_path)
    monkeypatch.setattr(paper.Scalper, "save", lambda self, r=1.0: (_ for _ in ()).throw(PermissionError("held")))
    real, n = paper.Scalper.log, []

    def log(self, event, **d):
        n.append(event)
        if len(n) % 3 == 0:
            raise PermissionError("log held")
        return real(self, event, **d)
    monkeypatch.setattr(paper.Scalper, "log", log)
    assert run(sc, clk, 2) == 0 and sc.stats["trades"] > 1
    assert "state not saved" in capsys.readouterr().err
