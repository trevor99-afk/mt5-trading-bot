# trading-bot

A day-trading research project for MetaTrader 5 (Exness, gold / EURUSD / Bitcoin), written in Python and MQL5.

> **Not ready for real money, and not cleared for live orders.**
> No strategy in this repository has passed its own validation gate. The order path (`mql5/ExecutorEA.mq5`,
> `bot/live/`) has known open problems and unreviewed changes. Use the paper programs only. This is not financial
> advice; trading can lose all the money you put in.

## What is in it

| Folder | What it does |
|---|---|
| `bot/data`, `bot/backtest` | tick downloader, bar builder, tick-exact backtester |
| `bot/strategies` | opening-range breakout, trend pullback, daily pivot, daily trend, 1-second scalper |
| `bot/validation` | walk-forward, pass/fail gate, log of every trial |
| `bot/risk`, `bot/live` | risk limits, demo trader, scalper, order ledger |
| `mql5` | `BridgeEA` (read-only prices) and `ExecutorEA` (orders, refuses non-demo accounts) |
| `scripts` | paper bots, studies, backtest lab |
| `tests` | regression tests; `tests/mql5_sim` compiles the real ExecutorEA against a simulated broker |

## Results so far

Gold (XAUUSDm, Standard account), real Exness ticks, after spread. Profit factor is gross profit divided by gross loss,
out of sample; the gate needs at least 1.3 and several other checks.

| Strategy | Profit factor | Gate |
|---|---|---|
| Pivot breakout, New York | 1.19 | fail |
| Daily trend ($50,000 account) | 1.16 | fail |
| Opening-range breakout, New York | 1.09 | fail |
| Trend pullback, New York | 1.06 | fail |
| Pivot breakout, London | 1.01 | fail |
| The other four session and mode combinations | 0.80 to 0.91 | fail |
| Tick scalping, VWAP fade, micro-range breakout (1.5 million simulated trades) | 0.08 to 0.71 | every year loses |

The scalping ideas earn about zero before costs and lose about the spread on every trade. Trades lasting one second
lost money in all 18 tested settings. Most results above, except daily trend, were tested with a $10,000 account;
in 2025 that was too small for daily trend's stop and its trades were skipped, and the others were not checked for this.

## Run it (Windows)

```
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest -q tests
```

Paper bots, which cannot send an order: log in to a **demo** account in MetaTrader 5, attach `mql5/BridgeEA.mq5` to one
chart, set `mt5_server` in `config/settings.toml`, then start `START-PAPER-TREND.bat` (gold, one trade a day) or
`START-PAPER-BOT.bat` (Bitcoin, 1-second trades).

Tests that need downloaded ticks are skipped without them. `tests/test_executor_ea.py` needs the Microsoft C++ build tools.
Account logins, passwords and webhooks are never stored in this repository: `secrets/`, `state/` and `data/` are ignored.
Comments that mention `PLAN.md` or `AGENTS.md` refer to internal notes that are not published.

Built with AI assistants (Claude, Codex and Copilot).
