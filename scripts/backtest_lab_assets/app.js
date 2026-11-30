"use strict";
/* Backtest lab page. All limits (holdout, risk cap, costs) are enforced by the server; the
   page only displays. Server text is always inserted with textContent. */

const LC = LightweightCharts;
const $ = (id) => document.getElementById(id);
const SECONDS = { "1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1D": 86400 };
const SPAN_DAYS = { "1m": 2, "5m": 10, "15m": 30, "1h": 120, "4h": 365, "1D": 800 };
const DAY = 86400;
const REASONS = { sl: "Stop", tp: "Target", time: "Time", kill_switch: "Drawdown limit", daily_limit: "Daily limit" };
const SESSION_NAMES = { london: "London", new_york: "New York" };

let meta = null;
let run = null;            // current result
let selected = 0;          // selected trade number (1-based), 0 = none
let tf = "1h";
let bars = [];             // loaded candles
let span = null;           // {from, to, first, limit} of the loaded candles
let generation = 0;        // drops answers that belong to an older view
let loading = false;
const history = [];

// ------------------------------------------------------------------ helpers
function el(tag, text, cls) {
  const e = document.createElement(tag);
  if (text !== undefined && text !== null) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}
const num = (v, d = 2) => (v === null || v === undefined) ? "–"
  : v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const signed = (v, d = 2) => (v === null || v === undefined) ? "–" : (v > 0 ? "+" : "") + num(v, d);
const when = (s) => new Date(s * 1000).toISOString().slice(0, 16).replace("T", " ");
const day = (s) => new Date(s * 1000).toISOString().slice(0, 10);
const addDays = (iso, n) => day(Date.parse(iso + "T00:00:00Z") / 1000 + n * DAY);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const digits = () => (meta.symbols.find((s) => s.name === run.request.symbol) || { digits: 3 }).digits;

async function api(path, options) {
  const r = await fetch(path, options);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.error || `request failed (${r.status})`);
  return body;
}
function status(text, bad) { $("status").textContent = text; $("status").className = bad ? "bad" : ""; }

// ------------------------------------------------------------------ form
function fillSelect(sel, items) {
  sel.replaceChildren(...items.map(([value, text]) => { const o = el("option", text); o.value = value; return o; }));
}
function showStrategy() {
  const s = meta.strategies[$("strategy").value];
  $("about").textContent = `${s.about} Runs in the trial log: ${s.log_count}.`;
  $("modeRow").hidden = !s.modes.length;
  fillSelect($("mode"), s.modes.map((m) => [m, m]));
  const keys = Object.keys(s.params);
  $("paramBox").hidden = !keys.length;
  $("params").replaceChildren(...keys.map((k) => {
    const p = s.params[k], label = el("label", p.label + " ");
    let input;
    if (p.type === "choice") {
      input = el("select");
      fillSelect(input, p.choices.map((c) => [c, c]));
    } else {
      input = el("input");
      Object.assign(input, { type: "number", min: p.min, max: p.max, step: p.type === "int" ? p.step : "any", required: true });
    }
    input.value = p.default;
    input.dataset.param = k;
    input.dataset.kind = p.type;
    label.append(input);
    return label;
  }));
}
function setPeriod() {
  const last = addDays(meta.limit, -1), v = $("preset").value;
  if (v === "all") { $("start").value = meta.first; $("end").value = last; }
  else if (v === "year") { $("start").value = addDays(meta.limit, -365); $("end").value = last; }
  else if (v !== "custom") {
    $("start").value = `${v}-01-01` < meta.first ? meta.first : `${v}-01-01`;
    $("end").value = `${v}-12-31` > last ? last : `${v}-12-31`;
  }
}
function buildForm() {
  fillSelect($("strategy"), Object.entries(meta.strategies).map(([k, s]) => [k, s.label]));
  fillSelect($("symbol"), meta.symbols.map((s) => [s.name, s.name]));
  fillSelect($("session"), meta.sessions.map((s) => [s, SESSION_NAMES[s] || s]));
  const last = addDays(meta.limit, -1), years = [];
  for (let y = +last.slice(0, 4); y >= +meta.first.slice(0, 4); y--) years.push([String(y), String(y)]);
  fillSelect($("preset"), [["year", "Last 12 months of test data"], ["all", "All test data"], ...years, ["custom", "Custom"]]);
  for (const id of ["start", "end"]) {
    $(id).min = meta.first;
    $(id).max = last;
    $(id).addEventListener("input", () => { $("preset").value = "custom"; });
  }
  const d = meta.defaults;
  for (const k of ["equity", "risk_pct", "spread_mult", "latency_ms", "slippage_points"]) $(k).value = d[k];
  for (const k of ["spread_mult", "latency_ms", "slippage_points"]) $(k).min = d[k];
  $("risk_pct").max = meta.risk_cap;
  $("killLabel").textContent = `Stop trading at ${d.max_drawdown_pct}% drawdown, like the live bot. Off: test every signal.`;
  $("strategy").addEventListener("change", showStrategy);
  $("preset").addEventListener("change", setPeriod);
  $("resetParams").addEventListener("click", showStrategy);
  $("form").addEventListener("submit", (e) => { e.preventDefault(); submit(); });
  showStrategy();
  setPeriod();
}
// Put a shown run's settings back in the form, so the form always matches the result.
function writeForm(q) {
  $("strategy").value = q.strategy;
  showStrategy();
  $("symbol").value = q.symbol;
  $("session").value = q.session;
  if (q.mode) $("mode").value = q.mode;
  for (const i of $("params").querySelectorAll("[data-param]")) i.value = q.params[i.dataset.param];
  $("start").value = q.start;
  $("end").value = addDays(q.end, -1);
  for (const o of $("preset").options) {          // name the preset if the dates are one
    $("preset").value = o.value;
    if (o.value === "custom") break;
    setPeriod();
    if ($("start").value === q.start && $("end").value === addDays(q.end, -1)) break;
    $("start").value = q.start;
    $("end").value = addDays(q.end, -1);
  }
  $("kill_switch").checked = q.kill_switch;
  for (const k of ["equity", "risk_pct", "spread_mult", "latency_ms", "slippage_points"]) $(k).value = q[k];
}
function readForm() {
  const params = {};
  for (const i of $("params").querySelectorAll("[data-param]"))
    params[i.dataset.param] = i.dataset.kind === "choice" ? i.value : Number(i.value);
  const body = {
    strategy: $("strategy").value, symbol: $("symbol").value, session: $("session").value, params,
    start: $("start").value, end: addDays($("end").value, 1), kill_switch: $("kill_switch").checked,
  };
  if (meta.strategies[body.strategy].modes.length) body.mode = $("mode").value;
  for (const k of ["equity", "risk_pct", "spread_mult", "latency_ms", "slippage_points"]) body[k] = Number($(k).value);
  return body;
}
async function submit() {
  $("run").disabled = true;
  $("results").classList.add("busy");
  const t0 = Date.now();
  try {
    let s = await api("/api/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(readForm()) });
    const id = s.id;
    while (s.status !== "done" || !s.result) {
      if (s.status === "error") throw new Error(s.error);
      if (s.status === "running") {
        status(`Running on ticks… ${Math.round((Date.now() - t0) / 1000)} s`);
        await new Promise((ok) => setTimeout(ok, 500));
      }
      s = await api(`/api/run?id=${encodeURIComponent(id)}`);
    }
    status(`Done: ${s.result.trades.length} trades.`);
    show(s.result);
  } catch (e) {
    status(e.message, true);
  } finally {
    $("run").disabled = false;
    $("results").classList.remove("busy");
  }
}

// ------------------------------------------------------------------ results
const startOfRun = () => Date.parse(run.request.start + "T00:00:00Z") / 1000;
const endOfRun = () => Date.parse(run.request.end + "T00:00:00Z") / 1000;
function label(r) {
  const q = r.request, s = meta.strategies[q.strategy];
  return `${s.label}${q.mode ? " (" + q.mode + ")" : ""}, ${q.symbol}, ${SESSION_NAMES[q.session] || q.session}`;
}
function show(result) {
  run = result;
  window.location.hash = "run=" + run.id;
  if (!history.some((h) => h.id === run.id)) history.unshift(run);
  const strategy = meta.strategies[run.request.strategy];
  strategy.log_count = Math.max(strategy.log_count, run.log_count);
  writeForm(run.request);
  $("empty").hidden = true;
  $("results").hidden = false;
  $("title").textContent = `${label(run)}: ${run.request.start} to ${addDays(run.request.end, -1)}`;
  $("csv").href = `/api/trades.csv?id=${encodeURIComponent(run.id)}`;
  notes();
  tiles();
  tables();
  drawEquity();
  selected = 0;
  $("tradeInfo").textContent = `${run.trades.length} trades`;
  setTf("1D", endOfRun());
}
function notes() {
  const s = run.summary, q = run.request, out = [];
  if (run.code_changed) out.push("The bot's code changed on disk after this lab was started, and this run used the older code. "
    + "Close the lab and start it again to use the new code.");
  if (s.killed) out.push(`Trading stopped early: ${run.killed_reason.replace(/\.\d+/, "")} (limit ${run.max_drawdown_limit_pct}%). `
    + "No trades were made after that, while trades per day and Sharpe still count the whole period. "
    + "Turn off the drawdown stop to test every signal.");
  if (!s.trades) out.push("No trades. See the rejected signals under Details.");
  else if (s.net_profit <= 0) out.push("This lost money after costs.");
  else out.push("Profitable in this period, but one run is not proof. Settings picked by looking at results are usually curve-fit: "
    + "only the walk-forward gate can pass a strategy.");
  if (s.trades && s.trades < 100) out.push(`Only ${s.trades} trades: too few to judge. The gate needs at least 300.`);
  if (run.gap_trades) out.push(`${run.gap_trades} ${run.gap_trades === 1 ? "trade was" : "trades were"} open while no prices came in for over `
    + `${run.gap_limit_s / 60} minutes (holiday, market break or missing data), marked "gap" in the list. Such a trade closes only when prices return, `
    + "which can be after the planned time: its result is less certain.");
  const spec = meta.symbols.find((x) => x.name === q.symbol);
  if (spec && !spec.verified) out.push(`${q.symbol} contract size and lot limits are defaults, not yet checked against your MT5 account.`);
  $("notes").replaceChildren(...out.map((t) => el("p", t)));
}
function tiles() {
  const s = run.summary;
  const pf = s.no_losing_trades ? "no losses" : num(s.profit_factor);
  const items = [
    ["Net result", `${signed(s.net_profit)} ${meta.currency}`, `${signed(s.return_pct)}%`],
    ["Profit factor", pf, "gate needs 1.30"],
    ["Win rate", s.win_rate_pct === undefined ? "–" : `${num(s.win_rate_pct, 1)}%`, ""],
    ["Average per trade", s.avg_r === undefined ? "–" : `${signed(s.avg_r, 3)} R`, s.expectancy_usd === undefined ? "" : `${signed(s.expectancy_usd)} ${meta.currency}`],
    ["Max drawdown", `${num(s.max_dd_mtm_pct)}%`, "open trades included"],
    ["Trades", num(s.trades, 0), `${num(s.trades_per_day)} per day`],
    ["Sharpe (yearly)", num(s.sharpe_daily_ann), ""],
  ];
  $("tiles").replaceChildren(...items.map(([k, v, sub]) => {
    const d = el("div"), dd = el("dd", v);
    if (sub) dd.append(el("small", sub));
    d.append(el("dt", k), dd);
    return d;
  }));
}
function table(id, head, rows) {
  // head: [text, isNumber]; rows: {cells, onPick, key}
  const tr = el("tr");
  for (const [text, right] of head) { const th = el("th", text, right ? "r" : ""); th.scope = "col"; tr.append(th); }
  const thead = el("thead"), tbody = el("tbody");
  thead.append(tr);
  for (const row of rows) {
    const r = el("tr");
    row.cells.forEach((c, i) => r.append(el("td", c, head[i][1] ? "r" : "")));
    if (row.onPick) {
      r.className = "pick";
      r.tabIndex = 0;
      r.addEventListener("click", row.onPick);
      r.addEventListener("keydown", (e) => { if (e.key === "Enter") row.onPick(); });
    }
    if (row.key !== undefined) r.dataset.key = row.key;
    tbody.append(r);
  }
  $(id).replaceChildren(thead, tbody);
}
function tables() {
  const s = run.summary, dg = digits();
  table("years", [["Year"], ["Trades", 1], ["Win rate", 1], ["Result", 1]],
    run.by_year.map((y) => ({ cells: [y.year, y.trades, `${num(y.win_rate_pct, 1)}%`, signed(y.pnl)] })));
  const rows = [["Final balance", num(s.final_equity)], ["Average win", num(s.avg_win_usd)], ["Average loss", num(s.avg_loss_usd)],
    ["Longest losing streak", s.longest_losing_streak ?? "–"], ["Commission", num(s.commission_usd)],
    ["Runs of this strategy in the log", run.log_count]];
  for (const [k, v] of Object.entries(s.exit_reasons || {})) rows.push([`Exits: ${REASONS[k] || k}`, v]);
  for (const [k, v] of Object.entries(s.rejections || {})) rows.push([`Not traded: ${k.replaceAll("_", " ")}`, v]);
  const q = run.request;
  rows.push(["Risk per trade", `${q.risk_pct}%`], ["Spread", `x${q.spread_mult}`], ["Order delay", `${q.latency_ms} ms`],
    ["Extra slippage", `${q.slippage_points} points`], ["Drawdown stop", q.kill_switch ? "on" : "off"]);
  for (const [k, v] of Object.entries(q.params)) rows.push([meta.strategies[q.strategy].params[k].label, v]);
  table("details", [["Item"], ["Value", 1]], rows.map((c) => ({ cells: c })));
  table("history", [["Run"], ["Trades", 1], ["PF", 1], ["Result", 1]], history.map((h) => ({
    cells: [`${label(h)} (${h.request.start} to ${addDays(h.request.end, -1)})`, h.summary.trades, num(h.summary.profit_factor), signed(h.summary.net_profit)],
    onPick: () => show(h),
  })));
  table("trades", [["#", 1], ["Side"], ["Entry (UTC)"], ["Price", 1], ["Lots", 1], ["Stop", 1], ["Target", 1], ["Exit (UTC)"],
    ["Price", 1], ["Closed by"], ["R", 1], [`Result (${meta.currency})`, 1], ["Balance", 1]],
  run.trades.map((t) => ({
    key: t.n, onPick: () => pick(t.n),
    cells: [t.n, t.side === 1 ? "Buy" : "Sell", when(t.entry_time), num(t.entry, dg), num(t.volume), num(t.sl, dg), num(t.tp, dg),
      when(t.exit_time), num(t.exit, dg), (REASONS[t.reason] || t.reason) + (t.max_gap_s > run.gap_limit_s ? " (gap)" : ""), signed(t.r), signed(t.pnl), num(t.equity_after)],
  })));
  $("prev").disabled = $("next").disabled = !run.trades.length;
}

// ------------------------------------------------------------------ charts
const charts = [];
function chartOptions() {
  return {
    autoSize: true,
    layout: { background: { color: css("--surface") }, textColor: css("--ink2"), attributionLogo: true, fontFamily: "Segoe UI, system-ui, sans-serif" },
    grid: { vertLines: { color: css("--line"), style: 1 }, horzLines: { color: css("--line"), style: 1 } },
    rightPriceScale: { borderColor: css("--line"), minimumWidth: 84 },
    timeScale: { borderColor: css("--line"), timeVisible: true, secondsVisible: false },
    crosshair: { mode: LC.CrosshairMode.Normal },
  };
}
function fitEquity() { for (const c of [eq, dd]) c.timeScale().fitContent(); }
function makeChart(id) { const c = LC.createChart($(id), chartOptions()); charts.push(c); return c; }

const price = makeChart("chart");
const candles = price.addSeries(LC.CandlestickSeries, { priceLineVisible: false, lastValueVisible: false });
const markers = LC.createSeriesMarkers(candles, []);
const lineOpts = { lineWidth: 2, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false, autoscaleInfoProvider: undefined };
const path = price.addSeries(LC.LineSeries, { ...lineOpts, lineStyle: LC.LineStyle.Dotted });
const stop = price.addSeries(LC.LineSeries, { ...lineOpts, title: "Stop", lastValueVisible: true });
const target = price.addSeries(LC.LineSeries, { ...lineOpts, title: "Target", lastValueVisible: true });
const eq = makeChart("equityChart");
const eqLine = eq.addSeries(LC.LineSeries, { lineWidth: 2, priceLineVisible: false });
const dd = makeChart("ddChart");
const ddArea = dd.addSeries(LC.AreaSeries, { lineWidth: 2, priceLineVisible: false, priceFormat: { type: "price", precision: 1, minMove: 0.1 } });
for (const c of [eq, dd]) c.applyOptions({ timeScale: { minBarSpacing: 0.01 } });
let eqBase = null;
// the charts get their width only after the hidden section is laid out
function fitLater() { requestAnimationFrame(() => requestAnimationFrame(fitEquity)); }
new ResizeObserver(fitLater).observe($("equityChart"));

function theme() {
  for (const c of charts) c.applyOptions(chartOptions());
  const up = css("--up"), down = css("--down");
  candles.applyOptions({ upColor: up, downColor: down, wickUpColor: up, wickDownColor: down, borderVisible: false });
  path.applyOptions({ color: css("--ink") });
  stop.applyOptions({ color: down });
  target.applyOptions({ color: css("--target") });
  eqLine.applyOptions({ color: up });
  ddArea.applyOptions({ lineColor: down, topColor: down + "00", bottomColor: down + "40" });
  if (run) { drawMarkers(); drawEquity(); }
}
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", theme);

function barTime(t, kind) {
  return tf === "1D" ? t[kind + "_day"] : Math.floor(t[kind + "_time"] / SECONDS[tf]) * SECONDS[tf];
}
function drawMarkers() {
  const ink = css("--ink"), out = [];
  if (bars.length) {
    const lo = bars[0].time, hi = bars[bars.length - 1].time;
    for (const t of run.trades) {
      const a = barTime(t, "entry"), b = barTime(t, "exit"), on = t.n === selected;
      const detail = on || tf === "1m" || tf === "5m";
      if (a >= lo && a <= hi) out.push({
        time: a, color: ink, size: on ? 2 : 1, price: t.entry,
        position: t.side === 1 ? "atPriceBottom" : "atPriceTop", shape: t.side === 1 ? "arrowUp" : "arrowDown",
        text: detail ? `${t.side === 1 ? "Buy" : "Sell"} #${t.n}` : "",
      });
      if (b >= lo && b <= hi && detail) out.push({
        time: b, color: ink, size: on ? 1 : 0.6, price: t.exit, position: "atPriceMiddle", shape: "circle",
        text: `${REASONS[t.reason] || t.reason} ${signed(t.r)} R`,
      });
    }
  }
  out.sort((x, y) => x.time - y.time);
  const t = run.trades[selected - 1], flat = (v) => {
    const a = barTime(t, "entry"), b = barTime(t, "exit");
    return a === b ? [{ time: a, value: v }] : [{ time: a, value: v }, { time: b, value: v }];
  };
  const show1 = t && bars.length && barTime(t, "entry") >= bars[0].time && barTime(t, "exit") <= bars[bars.length - 1].time && tf !== "1D";
  stop.setData(show1 ? flat(t.sl) : []);
  target.setData(show1 && t.tp !== null ? flat(t.tp) : []);
  path.setData(show1 && barTime(t, "entry") !== barTime(t, "exit")
    ? [{ time: barTime(t, "entry"), value: t.entry }, { time: barTime(t, "exit"), value: t.exit }] : []);
  markers.setMarkers(out);      // last: the chart turns their times into positions when they are set
}
async function fetchBars(from, to) {
  const r = await api(`/api/bars?symbol=${encodeURIComponent(run.request.symbol)}&tf=${tf}&from=${from}&to=${to}`);
  return { ...r, bars: r.bars.map(([time, open, high, low, close]) => ({ time, open, high, low, close })) };
}
function setBars(list) {
  bars = list;
  const dg = digits();
  const fmt = { priceFormat: { type: "price", precision: dg, minMove: 10 ** -dg } };
  for (const s of [candles, stop, target, path]) s.applyOptions(fmt);
  // the old trade's lines first: their points would stay on the time axis and shift every marker
  for (const x of [stop, target, path]) x.setData([]);
  candles.setData(bars);
  drawMarkers();
}
// Load `name` candles around a time (epoch seconds); older and newer ones load while scrolling.
async function setTf(name, center, focus) {
  const g = ++generation;
  tf = name;
  loading = true;
  for (const b of $("tfs").children) b.setAttribute("aria-pressed", String(b.textContent === tf));
  $("chart").classList.add("busy");
  const half = SPAN_DAYS[tf] * DAY / 2;
  try {
    let from = center - half, to = center + half, r = null;
    for (let i = 0; i < 4; i++) {               // a weekend or holiday window can be empty
      r = await fetchBars(Math.floor(Math.max(from, 0)), Math.ceil(to));
      if (g !== generation) return;
      if (r.bars.length) break;
      from -= half; to += half;
    }
    span = { from: r.from, to: r.to, first: r.first, limit: r.limit };
    setBars(r.bars);
    if (focus) {
      const i = bars.findIndex((b) => b.time >= barTime(focus, "entry"));
      const j = bars.findIndex((b) => b.time >= barTime(focus, "exit"));
      const pad = Math.max(25, (j - i) * 0.5);
      if (i >= 0) price.timeScale().setVisibleLogicalRange({ from: i - pad, to: Math.max(j, i) + pad });
    } else if (bars.length) {
      const k = bars.findIndex((b) => b.time >= center), c = k < 0 ? bars.length : k;
      const s = bars.findIndex((b) => b.time >= startOfRun());   // daily view: the whole run if it is loaded
      const width = tf === "1D" && s >= 0 && s < c ? Math.max(Math.min(c - s + 10, 400), 30) : 160;
      price.timeScale().setVisibleLogicalRange({ from: c - width, to: c + width / 8 });
    }
  } catch (e) {
    if (g === generation) status(e.message, true);
  } finally {
    if (g === generation) { loading = false; $("chart").classList.remove("busy"); }
  }
}
async function more(side) {
  if (loading || !span) return;
  if (side < 0 ? span.from <= span.first : span.to >= span.limit) return;
  const g = generation, step = SPAN_DAYS[tf] * DAY;
  loading = true;
  try {
    for (let i = 0; i < 4; i++) {
      const r = side < 0 ? await fetchBars(Math.max(span.from - step, span.first), span.from)
        : await fetchBars(span.to, Math.min(span.to + step, span.limit));
      if (g !== generation) return;
      if (side < 0) span.from = r.from; else span.to = r.to;
      if (r.bars.length) {
        const range = price.timeScale().getVisibleLogicalRange();
        const n = side < 0 ? r.bars.length : 0;
        setBars(side < 0 ? r.bars.concat(bars) : bars.concat(r.bars));
        if (range) price.timeScale().setVisibleLogicalRange({ from: range.from + n, to: range.to + n });
        break;
      }
      if (side < 0 ? span.from <= span.first : span.to >= span.limit) break;
    }
  } catch (e) {
    if (g === generation) status(e.message, true);
  } finally {
    if (g === generation) loading = false;
  }
}
price.timeScale().subscribeVisibleLogicalRangeChange((r) => {
  if (!r || loading || !bars.length) return;
  if (r.from < 20) more(-1);
  else if (r.to > bars.length - 5) more(1);
});
price.subscribeCrosshairMove((p) => {
  const b = p.seriesData.get(candles);
  if (!b) { $("ohlc").textContent = " "; return; }
  const dg = digits();
  $("ohlc").textContent = `${tf === "1D" ? day(b.time) : when(b.time)}   Open ${num(b.open, dg)}   High ${num(b.high, dg)}   Low ${num(b.low, dg)}   Close ${num(b.close, dg)}`;
});

function drawEquity() {
  const first = Date.parse(run.request.start + "T00:00:00Z") / 1000, start = run.summary.initial_equity;
  const points = new Map([[first, start]]);
  for (const t of run.trades) points.set(Math.floor(t.exit_time), t.equity_after);   // same second: last wins
  let peak = -Infinity;
  const line = [], down = [];
  for (const [time, value] of points) {
    peak = Math.max(peak, value);
    line.push({ time, value });
    down.push({ time, value: -100 * (peak - value) / peak });
  }
  eqLine.setData(line);
  ddArea.setData(down);
  if (eqBase) eqLine.removePriceLine(eqBase);
  eqBase = eqLine.createPriceLine({ price: start, color: css("--ink2"), lineWidth: 1, lineStyle: LC.LineStyle.Dashed, axisLabelVisible: true, title: "Start" });
  fitLater();
}
eq.subscribeCrosshairMove((p) => {
  const d = p.seriesData.get(eqLine);
  $("eqRead").textContent = d ? `${when(d.time)}   Balance ${num(d.value)} ${meta.currency}` : " ";
});

function pick(n) {
  selected = n;
  const t = run.trades[n - 1];
  for (const r of $("trades").querySelectorAll("tr[data-key]")) r.setAttribute("aria-selected", String(+r.dataset.key === n));
  $("tradeInfo").textContent = `#${n} of ${run.trades.length}`;
  setTf(["1m", "5m", "15m"].includes(tf) ? tf : "5m", (t.entry_time + t.exit_time) / 2, t);
  $("chart").scrollIntoView({ block: "center" });
}
function step(d) {
  if (!run || !run.trades.length) return;
  const n = selected ? selected + d : (d > 0 ? 1 : run.trades.length);
  if (n >= 1 && n <= run.trades.length) pick(n);
}
$("prev").addEventListener("click", () => step(-1));
$("next").addEventListener("click", () => step(1));

// ------------------------------------------------------------------ start
async function start() {
  meta = await api("/api/meta");
  $("tfs").replaceChildren(...meta.timeframes.map((name) => {
    const b = el("button", name);
    b.type = "button";
    b.addEventListener("click", () => {
      const t = run.trades[selected - 1];
      const r = price.timeScale().getVisibleLogicalRange();
      const i = r && bars.length ? Math.min(Math.max(Math.round((r.from + r.to) / 2), 0), bars.length - 1) : -1;
      const center = t ? (t.entry_time + t.exit_time) / 2 : (i >= 0 ? bars[i].time : endOfRun());
      setTf(name, center, t);
    });
    return b;
  }));
  buildForm();
  theme();
  const m = /^#run=([0-9a-f]{16})(?:&trade=(\d+))?$/.exec(window.location.hash);
  if (m) {
    const s = await api(`/api/run?id=${m[1]}`).catch(() => null);
    if (s && s.status === "done") {
      show(s.result);
      if (m[2] && +m[2] >= 1 && +m[2] <= run.trades.length) pick(+m[2]);
    }
  }
}
start().catch((e) => status(e.message, true));
