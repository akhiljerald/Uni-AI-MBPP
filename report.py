"""Writes <results folder>/report.html: one self-contained page (no internet needed) to explore the results.

  python report.py                      # reads ./results
  python report.py AI-MBPP-Results      # any folder run_all.py wrote with --results

Shows pass rate and output tokens against k per setup, pass rate against model size, and the outcome of
every function. Run it
wherever the results are; it needs no GPU and no extra packages.
"""

import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import run_all

CAUSES = ["Wrong answer", "Wrong function name", "Function missing", "Syntax error", "Timeout",
          "Other runtime error", "Unknown (rebuilt from log)"]


def classify(message, code):
    if message == "timeout":
        return "Timeout"
    if "AssertionError" in message:
        return "Wrong answer"
    if "SyntaxError" in message or "IndentationError" in message:
        return "Syntax error"
    missing = re.search(r"name '(\w+)' is not defined", message)
    if missing:
        defined = {name.lower() for name in re.findall(r"^\s*def (\w+)", code, re.MULTILINE)}
        if missing[1].lower() in defined or "Did you mean" in message:
            return "Wrong function name"
        if "import" not in message:
            return "Function missing"
    return "Other runtime error"


def failure_causes(row):
    """One cause per failed function of the attempt."""
    failed = len(row["subtasks_passed"]) - sum(row["subtasks_passed"])
    if not failed:
        return []
    if not row["calls"]:
        return ["Unknown (rebuilt from log)"] * failed
    if len(row["subtask_ids"]) == 1:
        return [classify(row["error"], row["code"])]
    return [classify(part.split(": ", 1)[-1], row["code"]) for part in row["error"].split("; ") if part]


def model_meta(names):
    """{model: {family, size}} for the models run_all knows; others are left out of the size chart."""
    meta = {}
    for name in names:
        try:
            _, family, size, _ = run_all.model_spec(name)
        except ValueError:
            continue
        meta[name] = {"family": family, "size": size}
    return meta


def page_data(results):
    marker = results / "dataset.txt"
    dataset = marker.read_text().strip() if marker.exists() else "mbpp"
    rows_by_k = {}
    for folder in results.glob("k*"):
        if folder.name[1:].isdigit() and (rows := run_all.load_rows(folder)):
            rows_by_k[int(folder.name[1:])] = rows
    assert rows_by_k, f"no results in {results}/k*/"
    scaling = run_all.scaling_table(rows_by_k) if 1 in rows_by_k else {}
    aggregates = []
    for k, rows in sorted(rows_by_k.items()):
        for (model, setup), s in run_all.summarize(rows).items():
            group = [r for r in rows if r["model"] == model and r["setup"] == setup]
            predicted = scaling.get((model, setup, k), {}).get("predicted")
            aggregates.append({
                "model": model, "setup": setup, "k": k, "attempts": s["attempts"],
                "tasks": s["pass_rate"],
                "functions": statistics.mean(statistics.mean(r["subtasks_passed"]) for r in group),
                "predicted": predicted,
                "output_tokens": s["completion_tokens"], "total_tokens": s["tokens"],
            })
    attempts = [
        {
            "model": r["model"], "setup": r["setup"], "k": k,
            "functions_passed": sum(r["subtasks_passed"]), "causes": failure_causes(r),
        }
        for k, rows in sorted(rows_by_k.items())
        for r in rows
    ]
    return {
        "dataset": {"mbpp": "MBPP+", "humaneval": "HumanEval+"}.get(dataset, dataset),
        "models": run_all.ordered_models({a["model"] for a in aggregates}),
        "model_meta": model_meta({a["model"] for a in aggregates}),
        "ks": sorted(rows_by_k),
        "setups": run_all.SETUPS,
        "causes": CAUSES,
        "aggregates": aggregates,
        "attempts": attempts,
    }


def write_report(results):
    data = json.dumps(page_data(results)).replace("</", "<\\/")
    path = results / "report.html"
    path.write_text(PAGE.replace("__DATA__", data), encoding="utf-8")
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB); open it in a browser")


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Single agent vs. agent team</title>
<style>
.viz-root {
  color-scheme: light;
  --surface-0: #f6f6f6; --surface-1: #ffffff; --border: #e0e0e0; --grid: #ececec; --axis: #999999;
  --text-primary: #191919; --text-secondary: #666666;
  --series-A: #257de0; --series-B: #f47230; --series-C: #00b894;
}
@media (prefers-color-scheme: dark) {
  .viz-root {
    color-scheme: dark;
    --surface-0: #111111; --surface-1: #191919; --border: #333333; --grid: #2a2a2a; --axis: #777777;
    --text-primary: #efefef; --text-secondary: #9c9c9c;
    --series-A: #338ced; --series-B: #e76624; --series-C: #00a888;
  }
}
* { box-sizing: border-box; }
body { margin: 0; }
.viz-root { font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; background: var(--surface-0);
  color: var(--text-primary); min-height: 100vh; padding: 24px; }
main { max-width: 1100px; margin: 0 auto; }
h1 { font-size: 22px; margin: 0 0 4px; }
h2 { font-size: 16px; margin: 0 0 2px; }
p.sub, .note { color: var(--text-secondary); margin: 0 0 12px; }
.filters { display: flex; flex-wrap: wrap; gap: 16px; align-items: center; margin: 16px 0; }
.filters label { color: var(--text-secondary); display: flex; gap: 6px; align-items: center; }
select, button { font: inherit; color: var(--text-primary); background: var(--surface-1);
  border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px; }
.seg button[aria-pressed="true"] { border-color: var(--text-primary); font-weight: 600; }
.grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(440px, 1fr)); gap: 16px; }
.card { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }
.section { margin-top: 32px; }
.legend { display: flex; flex-wrap: wrap; gap: 14px; margin: 8px 0; color: var(--text-secondary); font-size: 13px; }
.key { display: inline-block; vertical-align: middle; margin-right: 6px; }
.key.line { width: 16px; height: 0; border-top: 2px solid; }
.key.dash { width: 16px; height: 0; border-top: 2px dashed var(--text-secondary); opacity: .7; }
.key.rect { width: 10px; height: 10px; border-radius: 2px; }
svg { width: 100%; height: auto; display: block; overflow: visible; }
svg text { fill: var(--text-secondary); font-size: 12px; }
svg text.end-label { fill: var(--text-primary); font-size: 12px; }
svg text.in-bar { fill: #191919; font-size: 11px; font-weight: 600; }
.tip { position: fixed; pointer-events: none; background: var(--surface-1); border: 1px solid var(--border);
  border-radius: 8px; padding: 8px 10px; box-shadow: 0 4px 16px rgba(0,0,0,.15); font-size: 13px; display: none; z-index: 10; }
.tip .head { color: var(--text-secondary); margin-bottom: 4px; }
.tip .row { display: flex; gap: 8px; align-items: center; white-space: nowrap; }
.tip strong { min-width: 52px; }
details { margin-top: 8px; }
summary { cursor: pointer; color: var(--text-secondary); }
table { border-collapse: collapse; width: 100%; font-size: 13px; margin-top: 8px; }
th, td { text-align: left; padding: 4px 8px; border-bottom: 1px solid var(--border); }
th { color: var(--text-secondary); font-weight: 500; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
</style>
</head>
<body>
<div class="viz-root">
<main>
  <h1 id="title">Single agent vs. agent team</h1>
  <p class="sub" id="overview"></p>

  <div class="filters" role="group" aria-label="Filters for all charts">
    <label>Model <select id="model"></select></label>
    <span class="seg" role="group" aria-label="Pass-rate metric">
      <button data-metric="tasks" aria-pressed="true">Whole task passed</button>
      <button data-metric="functions" aria-pressed="false">Single functions passed</button>
    </span>
  </div>

  <div class="grid2">
    <div class="card">
      <h2 id="rate-title"></h2>
      <p class="note" id="rate-note"></p>
      <div class="legend" id="rate-legend"></div>
      <div id="rate-chart"></div>
      <details><summary>Table view</summary><div id="rate-table"></div></details>
    </div>
    <div class="card">
      <h2>Output tokens per attempt</h2>
      <p class="note">What each setup costs: plan and code tokens generated, averaged over attempts.</p>
      <div class="legend" id="cost-legend"></div>
      <div id="cost-chart"></div>
      <details><summary>Table view</summary><div id="cost-table"></div></details>
    </div>
  </div>

  <div class="section" id="size-section">
    <h2>By model size</h2>
    <p class="note">Same family, same tasks, same prompts: only the number of parameters changes. Uses the
      pass-rate metric chosen above; the model choice above does not apply here.</p>
    <div class="filters">
      <label>Family <select id="family"></select></label>
      <label>k (functions per task) <select id="size-k"></select></label>
    </div>
    <div class="card">
      <h2 id="size-title"></h2>
      <p class="note">If planning pays off for larger models, the B and C lines rise above A towards the right.</p>
      <div class="legend" id="size-legend"></div>
      <div id="size-chart"></div>
      <details open><summary>Table view</summary><div id="size-table"></div></details>
    </div>
  </div>

  <div class="section">
    <h2>Where attempts fail</h2>
    <div class="filters"><label>k (functions per task) <select id="k"></select></label></div>
    <div class="card">
      <h2>Functions by outcome</h2>
      <p class="note">Every function of every attempt: passed its EvalPlus test, or failed with the error shown.
        "Wrong function name": the code defines the function under another spelling, e.g. <code>remove_occ</code> for <code>remove_Occ</code>.</p>
      <div class="legend" id="cause-legend"></div>
      <div id="cause-chart"></div>
      <details><summary>Table view</summary><div id="cause-table"></div></details>
    </div>
  </div>
</main>
<div class="tip" id="tip" role="tooltip"></div>
</div>
<script type="application/json" id="data">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById("data").textContent);
const SETUPS = Object.keys(D.setups);
const state = { model: D.models[0], metric: "tasks", k: D.ks.find(k => k > 1) ?? D.ks[0], family: null, sizeK: D.ks[0] };
const color = s => `var(--series-${s})`;
const pct = v => v == null ? "–" : `${(v * 100).toFixed(1)}%`;
const int = v => Math.round(v).toLocaleString();
const SVG = "http://www.w3.org/2000/svg";

function svg(tag, attrs = {}, parent) {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (parent) parent.appendChild(node);
  return node;
}
function html(tag, text, parent, cls) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (cls) node.className = cls;
  if (parent) parent.appendChild(node);
  return node;
}

const tip = document.getElementById("tip");
function showTip(event, head, rows) {
  tip.replaceChildren();
  html("div", head, tip, "head");
  for (const row of rows) {
    const line = html("div", null, tip, "row");
    const key = html("span", null, line, `key ${row.dashed ? "dash" : "line"}`);
    key.style.borderColor = color(row.setup);
    html("strong", row.value, line);
    html("span", row.label, line);
  }
  tip.style.display = "block";
  const x = Math.min(event.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
  tip.style.left = `${x}px`;
  tip.style.top = `${event.clientY + 14}px`;
}
const hideTip = () => { tip.style.display = "none"; };

function legend(host, items) {
  host.replaceChildren();
  for (const item of items) {
    const span = html("span", null, host);
    const key = html("span", null, span, `key ${item.kind}`);
    if (item.setup) key.style[item.kind === "rect" ? "background" : "borderColor"] = color(item.setup);
    span.appendChild(document.createTextNode(item.label));
  }
}

function niceScale(value) {
  const raw = Math.max(value, 1) / 4, power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map(f => f * power).find(s => s >= raw);
  return { max: Math.ceil(Math.max(value, 1) / step) * step, step };
}

function lineChart(host, { series, yMax, step, format, xs = D.ks, tick = String, title = "k (functions per task)", head = k => `k = ${k}`, width = 520 }) {
  host.replaceChildren();
  const W = width, H = 280, m = { l: 48, r: 64, t: 12, b: 40 };
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, host);
  const x = k => m.l + (xs.length > 1 ? xs.indexOf(k) / (xs.length - 1) : 0.5) * (W - m.l - m.r);
  const y = v => m.t + (1 - v / yMax) * (H - m.t - m.b);
  for (let v = 0; v <= yMax + 1e-9; v += step) {
    svg("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: v ? "var(--grid)" : "var(--axis)" }, root);
    svg("text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end" }, root).textContent = format(v);
  }
  for (const k of xs) svg("text", { x: x(k), y: H - m.b + 18, "text-anchor": "middle" }, root).textContent = tick(k);
  svg("text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle" }, root).textContent = title;
  const solid = [];
  for (const s of series) {
    const points = s.points.filter(p => p.v != null);
    if (!points.length) continue;
    svg("path", {
      d: points.map((p, i) => `${i ? "L" : "M"}${x(p.k)},${y(p.v)}`).join(""), fill: "none",
      stroke: color(s.setup), "stroke-width": 2, "stroke-dasharray": s.dashed ? "5 4" : "none",
      opacity: s.dashed ? 0.6 : 1, "stroke-linejoin": "round",
    }, root);
    if (s.dashed) continue;
    for (const p of points)
      svg("circle", { cx: x(p.k), cy: y(p.v), r: 4, fill: color(s.setup), stroke: "var(--surface-1)", "stroke-width": 2 }, root);
    const last = points[points.length - 1];
    solid.push({ setup: s.setup, y: y(last.v), x: x(last.k), text: `${s.setup} ${format(last.v)}` });
  }
  solid.sort((a, b) => a.y - b.y);
  for (let i = 1; i < solid.length; i++) solid[i].y = Math.max(solid[i].y, solid[i - 1].y + 15);
  for (const label of solid) svg("text", { x: label.x + 10, y: label.y + 4, class: "end-label" }, root).textContent = label.text;

  const cross = svg("line", { y1: m.t, y2: H - m.b, stroke: "var(--axis)", "stroke-width": 1, visibility: "hidden" }, root);
  const hit = svg("rect", { x: m.l - 20, y: 0, width: W - m.l - m.r + 40, height: H, fill: "transparent", tabindex: 0 }, root);
  const at = k => {
    cross.setAttribute("x1", x(k)); cross.setAttribute("x2", x(k)); cross.setAttribute("visibility", "visible");
    return series.map(s => ({ s, p: s.points.find(p => p.k === k) }))
      .filter(({ p }) => p && p.v != null)
      .map(({ s, p }) => ({ setup: s.setup, dashed: s.dashed, value: format(p.v), label: s.label }));
  };
  hit.addEventListener("pointermove", event => {
    const box = root.getBoundingClientRect();
    const px = (event.clientX - box.left) * W / box.width;
    const k = xs.reduce((best, k) => Math.abs(x(k) - px) < Math.abs(x(best) - px) ? k : best, xs[0]);
    showTip(event, head(k), at(k));
  });
  hit.addEventListener("pointerleave", () => { hideTip(); cross.setAttribute("visibility", "hidden"); });
}

function table(host, head, rows) {
  host.replaceChildren();
  const t = html("table", null, host);
  const tr = html("tr", null, html("thead", null, t));
  head.forEach((h, i) => html("th", h, tr, i ? "num" : ""));
  const body = html("tbody", null, t);
  for (const row of rows) {
    const line = html("tr", null, body);
    row.forEach((cell, i) => html("td", cell, line, i ? "num" : ""));
  }
}

const agg = (model, setup, k) => D.aggregates.find(a => a.model === model && a.setup === setup && a.k === k);

function renderRate() {
  const tasks = state.metric === "tasks";
  document.getElementById("rate-title").textContent = tasks ? "Whole task passed" : "Single functions passed";
  document.getElementById("rate-note").textContent = tasks
    ? "Share of attempts where all k functions pass. Dashed: what k=1 predicts if the k functions were solved independently."
    : "Share of individual functions that pass, so large k still shows how much of the work is right.";
  const series = [];
  for (const setup of SETUPS) {
    series.push({ setup, label: D.setups[setup], points: D.ks.map(k => ({ k, v: agg(state.model, setup, k)?.[state.metric] })) });
    if (tasks) series.push({ setup, dashed: true, label: `${setup} predicted if independent`,
      points: D.ks.map(k => ({ k, v: agg(state.model, setup, k)?.predicted })) });
  }
  legend(document.getElementById("rate-legend"), [
    ...SETUPS.map(s => ({ kind: "line", setup: s, label: D.setups[s] })),
    ...(tasks ? [{ kind: "dash", label: "predicted if independent" }] : []),
  ]);
  lineChart(document.getElementById("rate-chart"), { series, yMax: 1, step: 0.25, format: v => `${Math.round(v * 100)}%` });
  table(document.getElementById("rate-table"), ["k", ...SETUPS.map(s => `${s} passed`), ...(tasks ? SETUPS.map(s => `${s} predicted`) : []), "attempts"],
    D.ks.map(k => [k, ...SETUPS.map(s => pct(agg(state.model, s, k)?.[state.metric])),
      ...(tasks ? SETUPS.map(s => pct(agg(state.model, s, k)?.predicted)) : []),
      agg(state.model, SETUPS[0], k)?.attempts ?? "–"]));
}

function renderCost() {
  const values = D.aggregates.filter(a => a.model === state.model).map(a => a.output_tokens);
  const series = SETUPS.map(setup => ({ setup, label: D.setups[setup], points: D.ks.map(k => ({ k, v: agg(state.model, setup, k)?.output_tokens })) }));
  legend(document.getElementById("cost-legend"), SETUPS.map(s => ({ kind: "line", setup: s, label: D.setups[s] })));
  const scale = niceScale(Math.max(...values));
  lineChart(document.getElementById("cost-chart"), { series, yMax: scale.max, step: scale.step, format: v => int(v) });
  table(document.getElementById("cost-table"), ["k", ...SETUPS.map(s => `${s} output tokens`), ...SETUPS.map(s => `${s} total tokens`)],
    D.ks.map(k => [k, ...SETUPS.map(s => int(agg(state.model, s, k)?.output_tokens ?? 0)), ...SETUPS.map(s => int(agg(state.model, s, k)?.total_tokens ?? 0))]));
}

function renderCauses() {
  const attempts = D.attempts.filter(a => a.model === state.model && a.k === state.k);
  const outcomes = ["Passed", ...D.causes];
  const counts = Object.fromEntries(SETUPS.map(s => [s, Object.fromEntries(outcomes.map(c => [c, 0]))]));
  for (const a of attempts) {
    counts[a.setup].Passed += a.functions_passed;
    for (const c of a.causes) counts[a.setup][c]++;
  }
  const causes = outcomes.filter(c => SETUPS.some(s => counts[s][c]));
  const total = Object.fromEntries(SETUPS.map(s => [s, outcomes.reduce((sum, c) => sum + counts[s][c], 0)]));
  legend(document.getElementById("cause-legend"), SETUPS.map(s => ({ kind: "rect", setup: s, label: D.setups[s] })));
  const host = document.getElementById("cause-chart");
  host.replaceChildren();
  const W = 1060, H = 300, m = { l: 44, r: 8, t: 20, b: 46 };
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, host);
  const { max: yMax, step } = niceScale(Math.max(...SETUPS.flatMap(s => causes.map(c => counts[s][c]))));
  const y = v => m.t + (1 - v / yMax) * (H - m.t - m.b);
  for (let v = 0; v <= yMax; v += step) {
    svg("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: v ? "var(--grid)" : "var(--axis)" }, root);
    svg("text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end" }, root).textContent = int(v);
  }
  const band = (W - m.l - m.r) / Math.max(causes.length, 1);
  const barW = Math.min(36, (band - 24) / SETUPS.length - 2);
  causes.forEach((cause, ci) => {
    const left = m.l + ci * band + (band - SETUPS.length * (barW + 2)) / 2;
    svg("text", { x: m.l + ci * band + band / 2, y: H - m.b + 18, "text-anchor": "middle" }, root).textContent = cause;
    SETUPS.forEach((setup, si) => {
      const v = counts[setup][cause], bx = left + si * (barW + 2), top = y(v), base = y(0), r = Math.min(4, base - top);
      if (v > 0) svg("path", {
        d: `M${bx},${base}V${top + r}Q${bx},${top} ${bx + r},${top}H${bx + barW - r}Q${bx + barW},${top} ${bx + barW},${top + r}V${base}Z`,
        fill: color(setup),
      }, root);
      const share = total[setup] ? `${Math.round(100 * v / total[setup])}%` : "";
      if (v > 0 && base - top >= 20) svg("text", { x: bx + barW / 2, y: top + 14, "text-anchor": "middle", class: "in-bar" }, root).textContent = share;
      else if (v > 0) svg("text", { x: bx + barW / 2, y: top - 4, "text-anchor": "middle" }, root).textContent = share;
      const hit = svg("rect", { x: bx - 1, y: m.t, width: barW + 2, height: base - m.t, fill: "transparent", tabindex: 0 }, root);
      hit.addEventListener("pointermove", e => showTip(e, `${cause}, k = ${state.k}`, [{ setup, value: `${v} of ${total[setup]} functions (${Math.round(100 * v / total[setup])}%)`, label: D.setups[setup] }]));
      hit.addEventListener("pointerleave", hideTip);
    });
  });
  table(document.getElementById("cause-table"), ["outcome", ...SETUPS], [...causes.map(c => [c, ...SETUPS.map(s => `${counts[s][c]} (${Math.round(100 * counts[s][c] / total[s])}%)`)]),
    ["Total functions", ...SETUPS.map(s => total[s])]]);
}

const families = [...new Set(Object.values(D.model_meta).map(m => m.family))];
const sizesOf = family => Object.entries(D.model_meta).filter(([, m]) => m.family === family).sort((a, b) => a[1].size - b[1].size);
const sizeLabel = size => `${size}B`;

function renderSize() {
  const section = document.getElementById("size-section");
  const ladders = families.filter(f => sizesOf(f).length > 1);
  section.hidden = !ladders.length;
  if (!ladders.length) return;
  const models = sizesOf(state.family);
  const k = state.sizeK, metric = state.metric;
  document.getElementById("size-title").textContent =
    `${metric === "tasks" ? "Whole task passed" : "Single functions passed"} by size · ${state.family} · k = ${k}`;
  const series = SETUPS.map(setup => ({ setup, label: D.setups[setup],
    points: models.map(([name, m]) => ({ k: m.size, v: agg(name, setup, k)?.[metric] })) }));
  legend(document.getElementById("size-legend"), SETUPS.map(s => ({ kind: "line", setup: s, label: D.setups[s] })));
  lineChart(document.getElementById("size-chart"), {
    series, yMax: 1, step: 0.25, format: v => `${Math.round(v * 100)}%`, width: 1060,
    xs: models.map(([, m]) => m.size), tick: sizeLabel, title: "model size (billions of parameters)",
    head: size => `${models.find(([, m]) => m.size === size)[0]} · ${sizeLabel(size)}`,
  });
  const gain = (name, s) => {
    const a = agg(name, "A", k)?.[metric], b = agg(name, s, k)?.[metric];
    return a == null || b == null ? "–" : `${((b - a) * 100).toFixed(1)}`;
  };
  table(document.getElementById("size-table"), ["model", "size", ...SETUPS, "B − A (points)", "C − A (points)"],
    models.map(([name, m]) => [name, sizeLabel(m.size), ...SETUPS.map(s => pct(agg(name, s, k)?.[metric])), gain(name, "B"), gain(name, "C")]));
}

function render() { renderRate(); renderCost(); renderSize(); renderCauses(); }

const modelSelect = document.getElementById("model");
for (const m of D.models) html("option", m, modelSelect).value = m;
modelSelect.addEventListener("change", () => { state.model = modelSelect.value; render(); });
const kSelect = document.getElementById("k");
for (const k of D.ks) html("option", k, kSelect).value = k;
kSelect.value = state.k;
kSelect.addEventListener("change", () => { state.k = Number(kSelect.value); renderCauses(); });
const familySelect = document.getElementById("family");
const ladderFamilies = families.filter(f => sizesOf(f).length > 1);
for (const f of ladderFamilies) html("option", f, familySelect).value = f;
state.family = ladderFamilies[0] ?? null;
familySelect.addEventListener("change", () => { state.family = familySelect.value; renderSize(); });
const sizeKSelect = document.getElementById("size-k");
for (const k of D.ks) html("option", k, sizeKSelect).value = k;
sizeKSelect.addEventListener("change", () => { state.sizeK = Number(sizeKSelect.value); renderSize(); });
for (const button of document.querySelectorAll("[data-metric]")) button.addEventListener("click", () => {
  state.metric = button.dataset.metric;
  document.querySelectorAll("[data-metric]").forEach(b => b.setAttribute("aria-pressed", String(b === button)));
  renderRate();
  renderSize();
});
document.getElementById("title").textContent = `Single agent vs. agent team on ${D.dataset}`;
document.title = `Single agent vs. agent team on ${D.dataset}`;
document.getElementById("overview").textContent =
  `${D.attempts.length.toLocaleString()} attempts · models: ${D.models.join(", ")} · k = ${D.ks.join(", ")} · 3 runs per task and setup`;
render();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    write_report(Path(sys.argv[1] if len(sys.argv) > 1 else "results"))
