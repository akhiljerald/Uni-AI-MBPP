"""Writes <results folder>/report.html: one self-contained page (no internet needed) that answers the three
project questions from the result files, with figures for pass rate, variance, tokens, time and task size.

  python report.py                      # reads ./results
  python report.py AI-MBPP-Results      # any folder run_all.py wrote with --results
"""

import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import run_all

CAUSES = ["Wrong answer", "Wrong function name", "Function missing", "Syntax error", "Timeout",
          "Other runtime error", "Unknown (rebuilt from log)"]
COMPARISONS = [("C", "A"), ("C", "B"), ("B", "A")]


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
    failed = len(row["subtasks_passed"]) - sum(row["subtasks_passed"])
    if not failed:
        return []
    if not row["calls"]:
        return ["Unknown (rebuilt from log)"] * failed
    if len(row["subtask_ids"]) == 1:
        return [classify(row["error"], row["code"])]
    return [classify(part.split(": ", 1)[-1], row["code"]) for part in row["error"].split("; ") if part]


def model_label(name):
    try:
        hub_id, _, _, thinking = run_all.model_spec(name)
    except ValueError:
        return name
    return hub_id.split("/")[-1] + (" (thinking)" if thinking else "")


def setup_stats(k, rows, predictions):
    stats = []
    for (model, setup), summary in run_all.summarize(rows).items():
        group = [row for row in rows if row["model"] == model and row["setup"] == setup]
        stats.append({
            "model": model, "setup": setup, "k": k,
            "attempts": summary["attempts"], "solved": summary["solved"],
            "pass_rate": summary["pass_rate"], "run_rates": summary["run_rates"], "run_sd": summary["run_sd"],
            "functions": statistics.mean(statistics.mean(row["subtasks_passed"]) for row in group),
            "predicted": predictions.get((model, setup, k), {}).get("predicted"),
            "prompt_tokens": statistics.mean(row["prompt_tokens"] for row in group),
            "output_tokens": summary["completion_tokens"],
            "gpu_seconds": summary["gpu_seconds"],
            "tokens_per_solve": summary["tokens"] * summary["attempts"] / summary["solved"] if summary["solved"] else None,
        })
    return stats


def paired_tests(k, rows):
    summary = run_all.summarize(rows)
    tests = []
    for model in {model for model, _ in summary}:
        for first, second in COMPARISONS:
            if (model, first) not in summary or (model, second) not in summary:
                continue
            only_first, only_second, p_value = run_all.discordant_pairs(rows, model, first, second)
            extra = run_all.cost_per_extra_solve(summary, model, second, first)
            tests.append({
                "model": model, "k": k, "first": first, "second": second,
                "only_first": only_first, "only_second": only_second, "p": p_value,
                "difference": summary[model, first]["pass_rate"] - summary[model, second]["pass_rate"],
                "extra_tokens_per_solve": extra[0] if extra else None,
            })
    return tests


def run_consistency(k, rows):
    solved_runs = defaultdict(list)
    for row in rows:
        solved_runs[row["model"], row["setup"], str(row["task_id"])].append(row["passed"])
    counts = defaultdict(Counter)
    for (model, setup, _), runs in solved_runs.items():
        counts[model, setup]["always" if all(runs) else "never" if not any(runs) else "sometimes"] += 1
    return [{"model": model, "setup": setup, "k": k, **count} for (model, setup), count in counts.items()]


def task_grid(rows):
    grid = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for row in rows:
        grid[row["model"]][str(row["task_id"])][row["setup"]] += row["passed"]
    return {model: {task: dict(cells) for task, cells in tasks.items()} for model, tasks in grid.items()}


def outcome_counts(k, rows):
    counts = defaultdict(Counter)
    for row in rows:
        counts[row["model"], row["setup"]]["Passed"] += sum(row["subtasks_passed"])
        counts[row["model"], row["setup"]].update(failure_causes(row))
    return [{"model": model, "setup": setup, "k": k, "counts": dict(count), "total": sum(count.values())}
            for (model, setup), count in counts.items()]


def page_data(results):
    rows_by_k = {}
    for folder in results.glob("k*"):
        if folder.name[1:].isdigit() and (rows := run_all.load_rows(folder)):
            rows_by_k[int(folder.name[1:])] = rows
    assert rows_by_k, f"no results in {results}/k*/"
    predictions = run_all.scaling_table(rows_by_k) if 1 in rows_by_k else {}
    marker = results / "dataset.txt"
    dataset = marker.read_text().strip() if marker.exists() else "mbpp"
    models = run_all.ordered_models({row["model"] for rows in rows_by_k.values() for row in rows})
    return {
        "dataset": {"mbpp": "MBPP+", "humaneval": "HumanEval+"}.get(dataset, dataset),
        "models": models,
        "labels": {model: model_label(model) for model in models},
        "ks": sorted(rows_by_k),
        "setups": run_all.SETUPS,
        "causes": ["Passed", *CAUSES],
        "runs": max(row["run"] for rows in rows_by_k.values() for row in rows) + 1,
        "tasks_at_k1": len({row["task_id"] for row in rows_by_k.get(1, [])}),
        "stats": [stat for k, rows in rows_by_k.items() for stat in setup_stats(k, rows, predictions)],
        "tests": [test for k, rows in rows_by_k.items() for test in paired_tests(k, rows)],
        "consistency": [entry for k, rows in rows_by_k.items() for entry in run_consistency(k, rows)],
        "outcomes": [entry for k, rows in rows_by_k.items() for entry in outcome_counts(k, rows)],
        "task_grid": {k: task_grid(rows) for k, rows in rows_by_k.items()},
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
.page {
  color-scheme: light;
  --paper: #ffffff; --ink: #1d1d1b; --muted: #5f5f5a; --rule: #dcdcd6; --grid: #ececea; --axis: #9a9a94;
  --series-A: #257de0; --series-B: #f47230; --series-C: #00b894;
  --heat-0: #efefef; --heat-1: #b6d5f8; --heat-2: #519ced; --heat-3: #1757ac;
  --heat-ink-dark: #191919; --heat-ink-light: #ffffff;
}
@media (prefers-color-scheme: dark) {
  .page {
    color-scheme: dark;
    --paper: #191919; --ink: #ececea; --muted: #a3a39e; --rule: #3a3a37; --grid: #2b2b29; --axis: #75756f;
    --series-A: #338ced; --series-B: #e76624; --series-C: #00a888;
    --heat-0: #2e2e2c; --heat-1: #0f4a96; --heat-2: #2370cd; --heat-3: #84b9f3;
    --heat-ink-dark: #ffffff; --heat-ink-light: #191919;
  }
}
* { box-sizing: border-box; }
body { margin: 0; }
.page { background: var(--paper); color: var(--ink); min-height: 100vh;
  font: 15px/1.6 -apple-system, "Segoe UI", system-ui, sans-serif; padding: 40px 24px 80px; }
main { max-width: 980px; margin: 0 auto; }
h1, h2 { font-family: Georgia, "Times New Roman", serif; font-weight: normal; }
h1 { font-size: 32px; line-height: 1.2; margin: 0 0 8px; }
h2 { font-size: 23px; margin: 48px 0 6px; padding-top: 16px; border-top: 1px solid var(--rule); }
p { margin: 0 0 12px; max-width: 72ch; }
.lede { font-size: 17px; color: var(--muted); max-width: 70ch; }
.meta { font-size: 13px; color: var(--muted); margin-top: 12px; }
.controls { position: sticky; top: 0; z-index: 5; background: var(--paper); padding: 10px 0; margin: 24px 0 0;
  border-bottom: 1px solid var(--rule); display: flex; gap: 20px; align-items: center; flex-wrap: wrap; font-size: 14px; }
.controls label { color: var(--muted); display: flex; gap: 6px; align-items: center; }
select { font: inherit; color: var(--ink); background: var(--paper); border: 1px solid var(--rule); padding: 3px 6px; }
figure { margin: 20px 0 8px; }
figcaption { font-size: 13px; color: var(--muted); margin-top: 6px; max-width: 80ch; }
figcaption b { color: var(--ink); font-weight: 600; }
.legend { display: flex; flex-wrap: wrap; gap: 16px; font-size: 13px; color: var(--muted); margin: 4px 0; }
.key { display: inline-block; width: 10px; height: 10px; margin-right: 6px; vertical-align: -1px; }
.key.dot { border-radius: 50%; width: 7px; height: 7px; background: var(--ink); vertical-align: 1px; }
.key.line { height: 0; width: 16px; border-top: 2px solid; vertical-align: 3px; }
.key.dash { height: 0; width: 16px; border-top: 2px dashed var(--muted); vertical-align: 3px; }
svg { display: block; width: 100%; height: auto; overflow: visible; }
svg text { fill: var(--muted); font-size: 12px; font-family: -apple-system, "Segoe UI", system-ui, sans-serif; }
svg text.value { fill: var(--ink); }
svg text.panel { fill: var(--ink); font-size: 13px; font-weight: 600; }
table { border-collapse: collapse; width: 100%; font-size: 13.5px; margin: 8px 0; font-variant-numeric: tabular-nums; }
th, td { padding: 5px 8px; border-bottom: 1px solid var(--rule); text-align: right; }
th { color: var(--muted); font-weight: 500; }
th:first-child, td:first-child { text-align: left; }
td.verdict { text-align: left; color: var(--muted); }
.answer { border-left: 3px solid var(--ink); padding: 2px 0 2px 14px; margin: 14px 0; }
.answer b { display: block; font-family: Georgia, serif; font-weight: normal; font-size: 18px; }
.grid-wrap { overflow-x: auto; }
#cause-table td, #cause-table th, #variance-table td, #answer-table td { white-space: nowrap; }
#cause-table { font-size: 12.5px; }
.heat { width: auto; }
.heat td { text-align: center; padding: 3px 0; min-width: 26px; border: 1px solid var(--paper); font-size: 12px; }
.heat th { text-align: center; font-size: 12px; padding: 3px 4px; }
.heat td:first-child, .heat th:first-child { text-align: left; padding-right: 10px; border: none; }
.heat tr.differs td:first-child { font-weight: 600; }
.tip { position: fixed; pointer-events: none; background: var(--paper); border: 1px solid var(--rule); padding: 7px 10px;
  font-size: 13px; box-shadow: 0 3px 12px rgba(0,0,0,.12); display: none; z-index: 10; max-width: 320px; }
.tip strong { font-weight: 600; display: block; }
ul.notes { padding-left: 18px; max-width: 76ch; }
ul.notes li { margin-bottom: 6px; }
</style>
</head>
<body>
<div class="page">
<main>
  <h1 id="title">Do agent teams write better code?</h1>
  <p class="lede" id="lede"></p>
  <p class="meta" id="meta"></p>

  <div class="controls" role="group" aria-label="Filters for the whole page">
    <label>Task size k <select id="k"></select></label>
    <span id="k-note" style="color:var(--muted)"></span>
  </div>

  <h2>1 · The three questions</h2>
  <p>Each setup ran on the same tasks with the same random seeds, so every attempt has a partner in the other
    setups. The p-value comes from an exact McNemar test on those pairs: it only looks at attempts where one setup
    solved the task and the other did not.</p>
  <div id="answers"></div>
  <table id="answer-table"></table>

  <h2>2 · Pass rate</h2>
  <figure>
    <div class="legend" id="legend-rate"></div>
    <div id="fig-rate"></div>
    <figcaption id="cap-rate"></figcaption>
  </figure>

  <h2>3 · Cost: tokens and time</h2>
  <p>Planning is not free. These figures show what each setup spends per attempt, and what one solved task costs
    once failures are paid for too.</p>
  <figure><div class="legend" id="legend-cost"></div><div id="fig-tokens"></div>
    <figcaption><b>Tokens per attempt.</b> Dark part: tokens the model generated. Light part: prompt tokens it read.
      Setup C pays for two prompts.</figcaption></figure>
  <figure><div id="fig-time"></div>
    <figcaption id="cap-time"></figcaption></figure>
  <figure><div id="fig-per-solve"></div>
    <figcaption><b>Tokens per solved task</b> (all tokens spent divided by tasks solved). The real price of a
      solution: an expensive setup that also fails more often pays twice.</figcaption></figure>

  <h2>4 · Variance: how much is luck?</h2>
  <p id="variance-intro"></p>
  <figure><div id="fig-consistency"></div>
    <figcaption><b>How often a task gives the same result.</b> For every task and setup: solved in all runs, in
      some runs, or in none. The middle part is where sampling luck decides the outcome.</figcaption></figure>
  <table id="variance-table"></table>

  <h2>5 · Bigger tasks</h2>
  <p>A composite task asks for k functions in one module and passes only if every function passes. If a separate
    planner helped with larger tasks, the C line would fall more slowly than the A line.</p>
  <figure><div class="legend" id="legend-k"></div><div id="fig-k"></div>
    <figcaption><b>Whole task passed, by task size.</b> Dashed: what k=1 predicts if the k functions were solved
      independently. Solid below dashed means combining functions costs extra.</figcaption></figure>
  <figure><div id="fig-k-functions"></div>
    <figcaption><b>Single functions passed, by task size.</b> Stays readable when whole tasks almost never pass.</figcaption></figure>

  <h2>6 · Why attempts fail</h2>
  <p>Every function that failed its test, by the error it raised. "Wrong function name": the code defines the
    function under another spelling, e.g. <code>remove_occ</code> for <code>remove_Occ</code>, so the test cannot call it.</p>
  <div class="grid-wrap"><table id="cause-table"></table></div>

  <h2>7 · Task by task</h2>
  <p>Solved runs per task. Bold task names mark tasks where the setups of a model disagree; those are the ones
    worth reading in the result files.</p>
  <div class="legend" id="legend-heat"></div>
  <div class="grid-wrap"><table class="heat" id="heat"></table></div>

  <h2>8 · Method and limits</h2>
  <ul class="notes" id="notes"></ul>
</main>
<div class="tip" id="tip" role="tooltip"></div>
</div>
<script type="application/json" id="data">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById("data").textContent);
const SETUPS = Object.keys(D.setups);
const SETUP_NAMES = { A: "single agent", B: "plan, then code", C: "planner + coder" };
const SVGNS = "http://www.w3.org/2000/svg";
const state = { k: D.ks.includes(1) ? 1 : D.ks[0] };
const label = model => D.labels[model] ?? model;
const pct = v => v == null ? "–" : `${Math.round(v * 100)}%`;
const pct1 = v => v == null ? "–" : `${(v * 100).toFixed(1)}%`;
const int = v => v == null ? "–" : Math.round(v).toLocaleString("en");
const pval = p => p < 0.001 ? "< 0.001" : p.toFixed(3);
const color = setup => `var(--series-${setup})`;

function el(tag, attrs = {}, parent) {
  const node = document.createElementNS(SVGNS, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (parent) parent.appendChild(node);
  return node;
}
function html(tag, text, parent, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  if (parent) parent.appendChild(node);
  return node;
}
const tip = document.getElementById("tip");
function showTip(event, lines) {
  tip.replaceChildren();
  lines.forEach((line, i) => html(i ? "div" : "strong", line, tip));
  tip.style.display = "block";
  tip.style.left = `${Math.min(event.clientX + 14, innerWidth - tip.offsetWidth - 8)}px`;
  tip.style.top = `${event.clientY + 14}px`;
}
const hideTip = () => { tip.style.display = "none"; };
function hover(node, lines) {
  node.setAttribute("tabindex", 0);
  node.addEventListener("pointermove", e => showTip(e, lines));
  node.addEventListener("pointerleave", hideTip);
  node.addEventListener("focus", () => { const b = node.getBoundingClientRect(); showTip({ clientX: b.right, clientY: b.top }, lines); });
  node.addEventListener("blur", hideTip);
}
function legend(host, items) {
  host.replaceChildren();
  for (const item of items) {
    const span = html("span", null, host);
    const key = html("span", null, span, `key ${item.kind ?? ""}`);
    if (item.setup) key.style[item.kind === "line" ? "borderColor" : "background"] = color(item.setup);
    if (item.fill) key.style.background = item.fill;
    span.appendChild(document.createTextNode(item.text));
  }
}
function niceScale(max) {
  const raw = Math.max(max, 1e-9) / 4, power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map(f => f * power).find(s => s >= raw);
  return { max: Math.ceil(max / step) * step, step };
}
function roundedTop(x, top, width, base) {
  const r = Math.min(4, Math.max(0, base - top), width / 2);
  return `M${x},${base}V${top + r}Q${x},${top} ${x + r},${top}H${x + width - r}Q${x + width},${top} ${x + width},${top + r}V${base}Z`;
}

const stat = (model, setup, k = state.k) => D.stats.find(s => s.model === model && s.setup === setup && s.k === k);
const test = (model, first, second, k = state.k) => D.tests.find(t => t.model === model && t.first === first && t.second === second && t.k === k);
const modelsAt = k => D.models.filter(m => SETUPS.some(s => stat(m, s, k)));

function groupedBars(host, { value, format, extra, lower, yMax, step, dots }) {
  host.replaceChildren();
  const models = modelsAt(state.k);
  const W = 940, H = 300, m = { l: 52, r: 10, t: 22, b: 44 };
  const root = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, host);
  const y = v => m.t + (1 - v / yMax) * (H - m.t - m.b);
  for (let v = 0; v <= yMax + 1e-9; v += step) {
    el("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: v ? "var(--grid)" : "var(--axis)" }, root);
    el("text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end" }, root).textContent = format(v);
  }
  const band = (W - m.l - m.r) / models.length, barW = Math.min(64, (band - 40) / 3 - 2);
  models.forEach((model, mi) => {
    const left = m.l + mi * band + (band - 3 * (barW + 2)) / 2;
    el("text", { x: m.l + mi * band + band / 2, y: H - m.b + 20, "text-anchor": "middle", class: "panel" }, root).textContent = label(model);
    SETUPS.forEach((setup, si) => {
      const s = stat(model, setup);
      if (!s || value(s) == null) return;
      const x = left + si * (barW + 2), base = y(0), top = y(value(s));
      el("path", { d: roundedTop(x, top, barW, base), fill: color(setup), opacity: lower ? 0.35 : 1 }, root);
      if (lower) el("path", { d: roundedTop(x, y(lower(s)), barW, base), fill: color(setup) }, root);
      const dotValues = dots ? dots(s) : [];
      dotValues.forEach((v, i) => el("circle", {
        cx: x + barW / 2 + (i - (dotValues.length - 1) / 2) * 9, cy: y(v), r: 3.5, fill: "var(--ink)", stroke: "var(--paper)", "stroke-width": 1.5,
      }, root));
      el("text", { x: x + barW / 2, y: Math.min(top, ...dotValues.map(y)) - 7, "text-anchor": "middle", class: "value" }, root).textContent = format(value(s));
      const hit = el("rect", { x: x - 1, y: m.t, width: barW + 2, height: base - m.t, fill: "transparent" }, root);
      hover(hit, [`${label(model)} · ${setup} ${SETUP_NAMES[setup]}`, ...extra(s)]);
    });
  });
}

function smallMultiples(host, { metric, predicted }) {
  host.replaceChildren();
  const models = D.models;
  const W = 940, H = 240, gap = 28, panelW = (W - gap * (models.length - 1)) / models.length, m = { l: 40, r: 34, t: 22, b: 36 };
  const root = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, host);
  models.forEach((model, mi) => {
    const ox = mi * (panelW + gap), ks = D.ks.filter(k => SETUPS.some(s => stat(model, s, k)));
    const x = k => ox + m.l + (D.ks.length > 1 ? D.ks.indexOf(k) / (D.ks.length - 1) : 0.5) * (panelW - m.l - m.r);
    const y = v => m.t + (1 - v) * (H - m.t - m.b);
    el("text", { x: ox + m.l, y: 12, class: "panel" }, root).textContent = label(model);
    for (const v of [0, 0.25, 0.5, 0.75, 1]) {
      el("line", { x1: ox + m.l, x2: ox + panelW - m.r, y1: y(v), y2: y(v), stroke: v ? "var(--grid)" : "var(--axis)" }, root);
      el("text", { x: ox + m.l - 6, y: y(v) + 4, "text-anchor": "end" }, root).textContent = `${v * 100}%`;
    }
    for (const k of ks) el("text", { x: x(k), y: H - m.b + 16, "text-anchor": "middle" }, root).textContent = k;
    el("text", { x: ox + (panelW + m.l - m.r) / 2, y: H - 4, "text-anchor": "middle" }, root).textContent = "k (functions per task)";
    for (const setup of SETUPS) {
      const points = ks.map(k => [k, stat(model, setup, k)]).filter(([, s]) => s);
      const line = (v, dashed) => {
        const pts = points.filter(([, s]) => v(s) != null);
        if (pts.length < 2) return;
        el("path", { d: pts.map(([k, s], i) => `${i ? "L" : "M"}${x(k)},${y(v(s))}`).join(""), fill: "none",
          stroke: color(setup), "stroke-width": 2, "stroke-dasharray": dashed ? "4 4" : "none", opacity: dashed ? 0.55 : 1 }, root);
      };
      line(s => s[metric]);
      if (predicted) line(s => (s.k > 1 ? s.predicted : s.pass_rate), true);
      for (const [k, s] of points) {
        el("circle", { cx: x(k), cy: y(s[metric]), r: 3.5, fill: color(setup), stroke: "var(--paper)", "stroke-width": 1.5 }, root);
        const hit = el("circle", { cx: x(k), cy: y(s[metric]), r: 11, fill: "transparent" }, root);
        hover(hit, [`${label(model)} · ${setup} ${SETUP_NAMES[setup]} · k=${k}`, `${pct1(s[metric])} passed`,
          ...(predicted && k > 1 ? [`${pct1(s.predicted)} predicted if independent`] : [])]);
      }
    }
  });
}

function verdict(first, second, firstName, secondName) {
  const models = modelsAt(state.k).filter(m => test(m, first, second));
  const better = models.filter(m => test(m, first, second).p < 0.05 && test(m, first, second).difference > 0);
  const worse = models.filter(m => test(m, first, second).p < 0.05 && test(m, first, second).difference < 0);
  const parts = [better.length
    ? `${better.map(label).join(" and ")} solved significantly more with ${firstName} than with ${secondName}.`
    : `No model solved significantly more with ${firstName} than with ${secondName}.`];
  if (worse.length) parts.push(`${worse.map(label).join(" and ")} did significantly worse with ${firstName}.`);
  return parts.join(" ");
}

function renderAnswers() {
  const host = document.getElementById("answers");
  host.replaceChildren();
  const models = modelsAt(state.k);
  const block = (title, text) => { const div = html("div", null, host, "answer"); html("b", title, div); html("span", text, div); };
  block("Does the team solve more tasks than a single agent? (C vs. A)", verdict("C", "A", "the team (C)", "the single agent (A)"));
  block("If so, is it the teamwork or just the planning? (C vs. B)",
    `${verdict("C", "B", "a separate planner (C)", "planning in one answer (B)")} ${verdict("B", "A", "planning (B)", "no planning (A)")}`);
  const extras = models.map(m => test(m, "C", "A")).filter(t => t && t.extra_tokens_per_solve != null);
  const ratios = models.map(m => [stat(m, "C"), stat(m, "A")]).filter(([c, a]) => c && a)
    .map(([c, a]) => (c.prompt_tokens + c.output_tokens) / (a.prompt_tokens + a.output_tokens));
  block("How much does each extra solved task cost?",
    `The team uses ${Math.min(...ratios).toFixed(1)}–${Math.max(...ratios).toFixed(1)}× the tokens of the single agent per attempt. ` +
    (extras.length
      ? `Where it solved more, each extra solved task cost about ${extras.map(t => `${int(t.extra_tokens_per_solve)} extra tokens (${label(t.model)})`).join(", ")}.`
      : "No model solved more tasks with the team than alone, so the extra tokens bought nothing."));

  const table = document.getElementById("answer-table");
  table.replaceChildren();
  const head = html("tr", null, html("thead", null, table));
  ["Model", "Comparison", "Pass rate", "Difference", "Only first solved", "Only second solved", "p", "Reading"].forEach(t => html("th", t, head));
  const body = html("tbody", null, table);
  for (const model of models) for (const [first, second] of [["C", "A"], ["C", "B"], ["B", "A"]]) {
    const t = test(model, first, second);
    if (!t) continue;
    const tr = html("tr", null, body);
    const reading = t.p >= 0.05 ? "could be chance" : t.difference > 0 ? `${first} better` : `${first} worse`;
    [label(model), `${first} vs ${second}`, `${pct(stat(model, first).pass_rate)} vs ${pct(stat(model, second).pass_rate)}`,
      `${t.difference > 0 ? "+" : ""}${(t.difference * 100).toFixed(1)} pts`, t.only_first, t.only_second, pval(t.p), reading]
      .forEach((v, i) => html("td", v, tr, i === 7 ? "verdict" : ""));
  }
}

function renderRate() {
  legend(document.getElementById("legend-rate"), [...SETUPS.map(s => ({ setup: s, text: `${s} · ${SETUP_NAMES[s]}` })), { kind: "dot", text: "one run" }]);
  groupedBars(document.getElementById("fig-rate"), {
    value: s => s.pass_rate, format: pct, yMax: 1, step: 0.25, dots: s => s.run_rates,
    extra: s => [`${pct1(s.pass_rate)} of ${s.attempts} attempts`, `runs: ${s.run_rates.map(pct).join(", ")}`],
  });
  const cap = document.getElementById("cap-rate");
  cap.replaceChildren();
  html("b", "Share of attempts that pass. ", cap);
  const what = state.k === 1 ? "the function passes" : `all ${state.k} functions pass`;
  cap.appendChild(document.createTextNode(`An attempt passes when ${what} every ${D.dataset} test. Bars: all runs together. Dots: each of the ${D.runs} runs on its own; their spread is the run-to-run variance.`));
}

function renderCost() {
  legend(document.getElementById("legend-cost"), SETUPS.map(s => ({ setup: s, text: `${s} · ${SETUP_NAMES[s]}` })));
  const statsAtK = D.stats.filter(s => s.k === state.k);
  const tokens = niceScale(Math.max(...statsAtK.map(s => s.prompt_tokens + s.output_tokens)));
  groupedBars(document.getElementById("fig-tokens"), {
    value: s => s.prompt_tokens + s.output_tokens, lower: s => s.output_tokens, format: int, yMax: tokens.max, step: tokens.step,
    extra: s => [`${int(s.output_tokens)} generated + ${int(s.prompt_tokens)} prompt tokens`],
  });
  const time = niceScale(Math.max(...statsAtK.map(s => s.gpu_seconds)));
  groupedBars(document.getElementById("fig-time"), {
    value: s => s.gpu_seconds, format: v => `${v.toFixed(1)} s`, yMax: time.max, step: time.step,
    extra: s => [`${s.gpu_seconds.toFixed(2)} GPU seconds per attempt`],
  });
  const cap = document.getElementById("cap-time");
  cap.replaceChildren();
  html("b", "GPU seconds per attempt. ", cap);
  cap.appendChild(document.createTextNode("Generation time only, measured per batch and split evenly over the batch's attempts. Compare setups within one model; across models it also reflects precision and hardware (Gemma runs in 32-bit floats on a T4)."));
  const perSolve = statsAtK.filter(s => s.tokens_per_solve != null);
  const solve = niceScale(Math.max(...perSolve.map(s => s.tokens_per_solve)));
  groupedBars(document.getElementById("fig-per-solve"), {
    value: s => s.tokens_per_solve, format: int, yMax: solve.max, step: solve.step,
    extra: s => [`${int(s.tokens_per_solve)} tokens per solved task`, `${s.solved} of ${s.attempts} attempts solved`],
  });
}

function renderVariance() {
  const rows = D.consistency.filter(c => c.k === state.k);
  const models = modelsAt(state.k);
  const sds = D.stats.filter(s => s.k === state.k).map(s => s.run_sd);
  const sometimes = rows.reduce((sum, c) => sum + (c.sometimes ?? 0), 0);
  const total = rows.reduce((sum, c) => sum + (c.always ?? 0) + (c.sometimes ?? 0) + (c.never ?? 0), 0);
  document.getElementById("variance-intro").textContent =
    `Every task ran ${D.runs} times per setup with sampling, so the same setup can solve a task in one run and fail it in the next. ` +
    `Here, ${sometimes} of ${total} task–setup pairs (${pct(sometimes / total)}) changed outcome between runs, and the pass rate of a single run ` +
    `moves by ${pct(Math.min(...sds))}–${pct(Math.max(...sds))} (standard deviation over runs). A gap between two setups smaller than that spread ` +
    `says little on its own, which is why section 1 uses a paired test instead of comparing averages.`;
  const host = document.getElementById("fig-consistency");
  host.replaceChildren();
  const bars = models.flatMap(model => SETUPS.map(setup => [model, setup, rows.find(c => c.model === model && c.setup === setup)])).filter(([, , c]) => c);
  const W = 940, rowH = 22, m = { l: 250, r: 20, t: 26, b: 8 }, H = m.t + bars.length * rowH + (models.length - 1) * 10 + m.b;
  const root = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, host);
  const parts = [["always", "solved in every run", 3], ["sometimes", "solved in some runs", 2], ["never", "never solved", 0]];
  let legendX = m.l;
  for (const [, text, step] of parts) {
    el("rect", { x: legendX, y: 4, width: 10, height: 10, fill: `var(--heat-${step})` }, root);
    el("text", { x: legendX + 15, y: 13 }, root).textContent = text;
    legendX += 170;
  }
  let yPos = m.t, lastModel = null;
  for (const [model, setup, c] of bars) {
    if (lastModel && lastModel !== model) yPos += 10;
    lastModel = model;
    el("text", { x: m.l - 10, y: yPos + rowH / 2 + 4, "text-anchor": "end" }, root).textContent = `${label(model)} · ${setup}`;
    const n = (c.always ?? 0) + (c.sometimes ?? 0) + (c.never ?? 0);
    let x = m.l;
    for (const [key, text, step] of parts) {
      const w = ((c[key] ?? 0) / n) * (W - m.l - m.r);
      if (w <= 0) continue;
      el("rect", { x: x + 1, y: yPos + 2, width: Math.max(w - 2, 0), height: rowH - 4, fill: `var(--heat-${step})` }, root);
      if (w > 26) {
        const t = el("text", { x: x + w / 2, y: yPos + rowH / 2 + 4, "text-anchor": "middle" }, root);
        t.textContent = c[key];
        t.style.fill = step >= 2 ? "var(--heat-ink-light)" : "var(--heat-ink-dark)";
      }
      hover(el("rect", { x, y: yPos, width: w, height: rowH, fill: "transparent" }, root),
        [`${label(model)} · ${setup} ${SETUP_NAMES[setup]}`, `${c[key]} of ${n} tasks ${text}`]);
      x += w;
    }
    yPos += rowH;
  }
  const table = document.getElementById("variance-table");
  table.replaceChildren();
  const head = html("tr", null, html("thead", null, table));
  ["Model", "Setup", ...Array.from({ length: D.runs }, (_, i) => `Run ${i + 1}`), "All runs", "Std. dev. over runs"].forEach(t => html("th", t, head));
  const body = html("tbody", null, table);
  for (const model of models) for (const setup of SETUPS) {
    const s = stat(model, setup);
    if (!s) continue;
    const tr = html("tr", null, body);
    [label(model), `${setup} · ${SETUP_NAMES[setup]}`, ...s.run_rates.map(pct), pct1(s.pass_rate), pct1(s.run_sd)].forEach(v => html("td", v, tr));
  }
}

function renderK() {
  legend(document.getElementById("legend-k"), [...SETUPS.map(s => ({ kind: "line", setup: s, text: `${s} · ${SETUP_NAMES[s]}` })), { kind: "dash", text: "predicted if functions were independent" }]);
  smallMultiples(document.getElementById("fig-k"), { metric: "pass_rate", predicted: true });
  smallMultiples(document.getElementById("fig-k-functions"), { metric: "functions", predicted: false });
}

function renderCauses() {
  const table = document.getElementById("cause-table");
  table.replaceChildren();
  const entries = D.outcomes.filter(o => o.k === state.k);
  const causes = D.causes.filter(c => entries.some(o => o.counts[c]));
  const head = html("tr", null, html("thead", null, table));
  ["Model", "Setup", ...causes, "Functions"].forEach(t => html("th", t, head));
  const body = html("tbody", null, table);
  for (const model of modelsAt(state.k)) for (const setup of SETUPS) {
    const o = entries.find(e => e.model === model && e.setup === setup);
    if (!o) continue;
    const tr = html("tr", null, body);
    html("td", label(model), tr);
    html("td", `${setup} · ${SETUP_NAMES[setup]}`, tr);
    for (const cause of causes) {
      const share = (o.counts[cause] ?? 0) / o.total;
      const td = html("td", share ? `${Math.round(share * 100)}%` : "·", tr);
      td.title = `${o.counts[cause] ?? 0} of ${o.total} functions`;
      if (share) td.style.background = `color-mix(in srgb, var(--heat-2) ${Math.round(Math.min(share / 0.6, 1) * 38)}%, transparent)`;
    }
    html("td", o.total, tr);
  }
}

function renderHeat() {
  legend(document.getElementById("legend-heat"), Array.from({ length: D.runs + 1 }, (_, n) => ({ fill: `var(--heat-${Math.min(n, 3)})`, text: `solved in ${n} of ${D.runs} runs` })));
  const grid = D.task_grid[state.k] ?? {};
  const models = modelsAt(state.k).filter(m => grid[m]);
  const tasks = [...new Set(models.flatMap(m => Object.keys(grid[m])))].sort((a, b) => (parseInt(a) - parseInt(b)) || a.localeCompare(b));
  const table = document.getElementById("heat");
  table.replaceChildren();
  const thead = html("thead", null, table);
  const top = html("tr", null, thead);
  html("th", "", top);
  for (const model of models) html("th", label(model), top).colSpan = 3;
  const sub = html("tr", null, thead);
  html("th", "Task", sub);
  for (const model of models) for (const setup of SETUPS) html("th", setup, sub);
  const body = html("tbody", null, table);
  for (const task of tasks) {
    const differs = models.some(m => new Set(SETUPS.map(s => grid[m][task]?.[s] ?? 0)).size > 1);
    const tr = html("tr", null, body, differs ? "differs" : "");
    html("td", task, tr);
    for (const model of models) for (const setup of SETUPS) {
      const n = grid[model][task]?.[setup] ?? 0;
      const td = html("td", n, tr);
      td.style.background = `var(--heat-${Math.min(n, 3)})`;
      td.style.color = n >= 2 ? "var(--heat-ink-light)" : "var(--heat-ink-dark)";
      td.title = `${label(model)} · task ${task} · ${setup}: solved in ${n} of ${D.runs} runs`;
    }
  }
}

function renderHeader() {
  const k1 = D.stats.filter(s => s.k === 1);
  const solvedBySetup = SETUPS.map(setup => [setup, k1.filter(s => s.setup === setup).reduce((sum, s) => sum + s.solved, 0)]);
  const attempts = k1.filter(s => s.setup === "A").reduce((sum, s) => sum + s.attempts, 0);
  document.getElementById("lede").textContent =
    `Three ways for the same small model to write code: alone (A), with a plan written in the same answer (B), or as a ` +
    `planner–coder team (C). Over all ${D.models.length} models and ${attempts} attempts per setup, the single agent passed ${solvedBySetup[0][1]}, ` +
    `plan-then-code ${solvedBySetup[1][1]} and the team ${solvedBySetup[2][1]}, while the team spent the most tokens.`;
  document.getElementById("meta").textContent =
    `${D.models.map(label).join(" · ")} — ${D.tasks_at_k1} ${D.dataset} tasks, ${D.runs} runs per task and setup, task sizes k = ${D.ks.join(", ")}.`;
}

function renderNotes() {
  const notes = [
    `Tasks: the first ${D.tasks_at_k1} test tasks of ${D.dataset}, the hand-checked MBPP problems with many more hidden tests than MBPP's three. The model sees the task and MBPP's three example tests; grading runs the full ${D.dataset} test in a separate process.`,
    `All three setups use the same model, the same task text and the same random seed for a given task and run; only the instructions differ. Sampling at temperature 0.7, so runs can differ.`,
    `Composite tasks (k > 1) bundle k independent functions. They are bigger, but their parts do not depend on each other, so a planner has little to coordinate.`,
    `With ${D.tasks_at_k1} tasks and ${D.runs} runs, differences below about 10 percentage points cannot be told apart from chance.`,
    `Tokens are the fair cost measure across machines. GPU seconds depend on the GPU, the number precision and the batching.`,
    `Llama 3.2 1B was planned but not run: access to the gated model was not granted in time.`,
  ];
  document.getElementById("notes").replaceChildren(...notes.map(n => html("li", n)));
}

function render() {
  const missing = D.models.filter(m => !modelsAt(state.k).includes(m));
  document.getElementById("k-note").textContent = missing.length ? `(${missing.map(label).join(", ")} not run at k=${state.k})` : "";
  renderAnswers(); renderRate(); renderCost(); renderVariance(); renderCauses(); renderHeat();
}

const kSelect = document.getElementById("k");
for (const k of D.ks) html("option", k === 1 ? "1 (single tasks)" : `${k} functions per task`, kSelect).value = k;
kSelect.value = state.k;
kSelect.addEventListener("change", () => { state.k = Number(kSelect.value); render(); });
document.getElementById("title").textContent = `Do agent teams write better code?`;
renderHeader(); renderNotes(); renderK(); render();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    write_report(Path(sys.argv[1] if len(sys.argv) > 1 else "results"))
