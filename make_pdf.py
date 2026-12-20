"""Builds the report PDF from the result files: a short A4 report with the answers to the three questions,
the charts and the planning analysis. Needs matplotlib and Google Chrome (used headless to print the page).

  python make_pdf.py                         # reads ./results, writes ./Jerald_AkhilTarun_432582_Report.pdf
  python make_pdf.py <results folder> <output pdf>
"""

import base64
import io
import subprocess
import sys
import tempfile
import textwrap
from html import escape
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import report

RESULTS = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "Jerald_AkhilTarun_432582_Report.pdf").resolve()
data = report.page_data(RESULTS)
SETUPS = ["A", "B", "C"]
NAMES = {"A": "single agent", "B": "plan, then code", "C": "planner + coder"}
COLORS = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}
REPOSITORY_URL = "https://github.com/akhiljerald/Uni-AI-MBPP/tree/master"
models = data["models"]
labels = data["labels"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans",
                     "axes.edgecolor": "#9a9a94", "axes.labelcolor": "#5f5f5a", "xtick.color": "#5f5f5a", "ytick.color": "#5f5f5a"})


def stat(model, setup, k=1):
    return next((s for s in data["stats"] if s["model"] == model and s["setup"] == setup and s["k"] == k), None)


def test(model, first, second, k=1):
    return next((t for t in data["tests"] if t["model"] == model and t["first"] == first and t["second"] == second and t["k"] == k), None)


def significant(first, second, direction):
    return [m for m in models if (t := test(m, first, second)) and t["p"] < 0.05 and (t["difference"] > 0) == (direction > 0)]


def ratio_range(value, setup):
    ratios = [value(stat(m, setup)) / value(stat(m, "A")) for m in models]
    return f"{min(ratios):.1f} to {max(ratios):.1f} times"


def naming_error_share(k, setup):
    entries = [o for o in data["outcomes"] if o["k"] == k and o["setup"] == setup]
    broken = sum(o["counts"].get("Wrong function name", 0) + o["counts"].get("Function missing", 0) for o in entries)
    return round(100 * broken / sum(o["total"] for o in entries))


def percent(value, digits=0):
    return f"{value * 100:.{digits}f}%"


def figure(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=220)
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}">'


def bar_chart(value, ylabel, fmt, ylim=None, height=2.0, width_inches=6.8):
    fig, ax = plt.subplots(figsize=(width_inches, height))
    narrow = width_inches < 5
    width = 0.26
    for i, setup in enumerate(SETUPS):
        xs = [m + (i - 1) * width for m in range(len(models))]
        values = [value(stat(model, setup)) for model in models]
        ax.bar(xs, values, width - 0.03, color=COLORS[setup], label=f"{setup} · {NAMES[setup]}")
        for x, v in zip(xs, values):
            ax.annotate(fmt(v), (x, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=6.5 if narrow else 8, color="#1d1d1b")
    ax.set_xticks(range(len(models)), [textwrap.fill(labels[m], 15) if narrow else labels[m] for m in models], fontsize=7 if narrow else 9)
    ax.set_ylabel(ylabel)
    ax.set_ylim(*(ylim or (0, max(value(s) for s in data["stats"] if s["k"] == 1) * 1.15)))
    ax.yaxis.grid(True, color="#ececea")
    ax.set_axisbelow(True)
    if not narrow:
        ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.22), fontsize=8)
    fig.tight_layout()
    return figure(fig)


def legend_row():
    return "<p class='legend'>" + "".join(f"<span style='background:{COLORS[s]}'></span>{escape(setup_name(s))}" for s in SETUPS) + "</p>"


def consistency_chart():
    fig, ax = plt.subplots(figsize=(6.8, 2.5))
    rows = [(m, s, next(c for c in data["consistency"] if c["model"] == m and c["setup"] == s and c["k"] == 1)) for m in models for s in SETUPS]
    parts = [("always", "solved in every run", "#1757ac"), ("sometimes", "solved in some runs", "#519ced"), ("never", "never solved", "#e3e3e0")]
    for y, (model, setup, counts) in enumerate(reversed(rows)):
        left = 0
        for key, name, colour in parts:
            n = counts.get(key, 0)
            ax.barh(y, n, left=left, color=colour, edgecolor="white", linewidth=1.5, label=name if y == 0 else None)
            if n >= 2:
                ax.text(left + n / 2, y, str(n), ha="center", va="center", fontsize=7.5, color="white" if key != "never" else "#1d1d1b")
            left += n
    ax.set_yticks(range(len(rows)), [f"{labels[m]} · {s}" for m, s, _ in reversed(rows)], fontsize=7.5)
    ax.set_xlabel(f"Tasks (of {data['tasks_at_k1']})")
    ax.set_xticks(range(0, data["tasks_at_k1"] + 1, 5))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.4, 1.14), fontsize=8)
    fig.tight_layout()
    return figure(fig)


def task_size_chart(metric, ylabel, predicted=False):
    fig, axes = plt.subplots(1, len(models), figsize=(6.8, 1.75), sharey=True)
    for ax, model in zip(axes, models):
        for setup in SETUPS:
            points = [(k, stat(model, setup, k)) for k in data["ks"] if stat(model, setup, k)]
            ax.plot([k for k, _ in points], [s[metric] * 100 for _, s in points], "-o", color=COLORS[setup],
                    label=f"{setup} · {NAMES[setup]}", linewidth=1.6, markersize=3.5)
            if predicted:
                ax.plot([k for k, _ in points], [s["predicted"] * 100 for _, s in points], "--", color=COLORS[setup], linewidth=1, alpha=0.7)
        ax.set_title(labels[model], fontsize=8.5)
        ax.set_xticks(data["ks"])
        ax.set_xlabel("functions per task (k)")
        ax.set_ylim(0, 100)
        ax.yaxis.grid(True, color="#ececea")
    axes[0].set_ylabel(ylabel)
    axes[-1].legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    return figure(fig)


def won_lost_chart():
    fig, ax = plt.subplots(figsize=(6.8, 1.8))
    rows = sorted((e for e in data["planning"] if e["k"] <= 3), key=lambda e: (e["k"], e["setup"]))
    for y, entry in enumerate(reversed(rows)):
        ax.barh(y, entry["won"], color=COLORS[entry["setup"]], height=0.62)
        ax.barh(y, -entry["lost"], color=COLORS[entry["setup"]], alpha=0.45, height=0.62)
        ax.text(entry["won"] + 0.6, y, f"won {entry['won']}", va="center", fontsize=7.5)
        ax.text(-entry["lost"] - 0.6, y, f"lost {entry['lost']}", va="center", ha="right", fontsize=7.5)
    ax.axvline(0, color="#9a9a94", linewidth=1)
    ax.set_yticks(range(len(rows)), [f"k={e['k']} · {e['setup']} · {NAMES[e['setup']]}" for e in reversed(rows)], fontsize=7.5)
    limit = max(max(e["lost"], e["won"]) for e in rows) + 10
    ax.set_xlim(-limit, limit)
    ax.set_xticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Lost to A (left) and won from A (right), all models", fontsize=8.5, color="#5f5f5a", loc="left")
    fig.tight_layout()
    return figure(fig)


def table(header, rows):
    head = "".join(f"<th>{escape(str(h))}</th>" for h in header)
    body = ""
    for i, row in enumerate(rows):
        span = 1
        while i + span < len(rows) and rows[i + span][0] == row[0]:
            span += 1
        first = "" if i and rows[i - 1][0] == row[0] else f"<td rowspan='{span}' class='group'>{escape(str(row[0]))}</td>"
        body += "<tr>" + first + "".join(f"<td>{escape(str(v))}</td>" for v in row[1:]) + "</tr>"
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def section(title, *parts, level=2):
    return f"<section><h{level}>{escape(title)}</h{level}>{''.join(parts)}</section>"


def paragraph(text):
    return f"<p>{escape(text)}</p>"


def bullets(items):
    return "<ul>" + "".join(f"<li>{escape(item)}</li>" for item in items) + "</ul>"


def link(url, text):
    return f"<a href='{escape(url)}'>{escape(text)}</a>"


def raw_bullets(items):
    return "<ul>" + "".join(f"<li>{item}</li>" for item in items) + "</ul>"


def caption(text):
    return f"<p class='caption'>{escape(text)}</p>"


def setup_name(setup):
    return f"{setup} · {NAMES[setup]}"


tokens = lambda s: s["prompt_tokens"] + s["output_tokens"]
per_solve = lambda s: s["tokens_per_solve"]
team_better = significant("C", "A", 1)
helped = significant("C", "B", 1) + significant("B", "A", 1)
hurt = significant("B", "A", -1)
answers = [
    ("Does the team solve more than a single agent?",
     f"Yes, for {' and '.join(labels[m] for m in team_better)}." if team_better else
     "No. The team never solved significantly more tasks than the single agent did, and it cost a lot more. "
     f"Per solved task, B used {ratio_range(per_solve, 'B')} as many tokens as A, and C used {ratio_range(per_solve, 'C')} as many. "
     "Once cost is counted, A is the best of the three setups."),
    ("Is it the teamwork or just the planning?",
     ("Planning helped for some models." if helped else "Neither. Adding a plan did not help, and splitting the work between two agents did not help either.")
     + (f" For {' and '.join(labels[m] for m in hurt)}, planning made the results significantly worse." if hurt else "")),
    ("How much does each extra solved task cost?",
     f"The team used {ratio_range(tokens, 'C')} as many tokens as the single agent"
     + ("." if team_better else ". Since it solved no more tasks, there was no extra solved task to pay for.")),
]
test_rows = [[labels[m], f"{first} vs {second}", f"{percent(stat(m, first)['pass_rate'])} vs {percent(stat(m, second)['pass_rate'])}",
              f"{t['difference'] * 100:+.1f} pts", t["only_first"], t["only_second"], "< 0.001" if t["p"] < 0.001 else f"{t['p']:.3f}"]
             for m in models for first, second in report.COMPARISONS if (t := test(m, first, second))]

consistency_k1 = [c for c in data["consistency"] if c["k"] == 1]
changed = sum(c.get("sometimes", 0) for c in consistency_k1) / sum(c.get("always", 0) + c.get("sometimes", 0) + c.get("never", 0) for c in consistency_k1)
variance_rows = [[labels[m], s, *[percent(r) for r in stat(m, s)["run_rates"]], percent(stat(m, s)["pass_rate"], 1), percent(stat(m, s)["run_sd"], 1)]
                 for m in models for s in SETUPS]

outcomes_k1 = [o for o in data["outcomes"] if o["k"] == 1]
causes = [c for c in data["causes"] if any(o["counts"].get(c) for o in outcomes_k1)]
cause_rows = [[labels[o["model"]], o["setup"], *[percent(o["counts"].get(c, 0) / o["total"]) if o["counts"].get(c) else "·" for c in causes], o["total"]]
              for m in models for s in SETUPS for o in outcomes_k1 if o["model"] == m and o["setup"] == s]

planning = sorted((e for e in data["planning"] if e["k"] <= 3), key=lambda e: (e["k"], e["setup"]))
won, lost = sum(e["won"] for e in planning), sum(e["lost"] for e in planning)
planning_rows = []
for e in planning:
    c = e["causes"]
    planning_rows.append([e["k"], e["setup"], e["won"], e["lost"], c.get("Wrong answer", 0),
                          c.get("Other runtime error", 0) + c.get("Syntax error", 0) + c.get("Timeout", 0),
                          c.get("Wrong function name", 0) + c.get("Function missing", 0),
                          "–" if e["length_ratio"] is None else f"{e['length_ratio']:.1f}×"])
context_rows = [[labels[m], *[f"{max(e['max'] for e in data['context'] if e['model'] == m and e['setup'] == s):.1f}%" for s in SETUPS],
                 ", ".join(str(k) for k in data["ks"] if stat(m, "A", k))] for m in models]
ratios_code = [e["length_ratio"] for e in planning if e["length_ratio"]]
peak_context = max(e["max"] for e in data["context"])

hub_ids = {m: report.run_all.MODELS[m][0] for m in models}
model_links = ", ".join(link(f"https://huggingface.co/{hub_ids[m]}", labels[m]) for m in models[:-1]) + " and " + link(f"https://huggingface.co/{hub_ids[models[-1]]}", labels[models[-1]])
dataset_link = link("https://huggingface.co/datasets/evalplus/mbppplus", data["dataset"])
body = [
    f"<h1>Do agent teams write better code?</h1>",
    paragraph("Can a small model write better code when one agent plans and another one writes the code? We tested this with three setups. "
              "In A, one agent simply writes the code. In B, one agent writes a plan and then the code, in the same answer. "
              "In C, a planner agent writes the plan and hands it to a separate coder agent."),
    section("1 · Setup and limits",
            raw_bullets([f"Models: {model_links}. Every setup used the same model, the same tasks and the same random seeds. Only the instructions changed.",
                         f"Tasks: the first {data['tasks_at_k1']} tasks of {dataset_link}, each run {data['runs']} times per setup with sampling "
                         f"(temperature {report.run_all.TEMPERATURE}, top-p {report.run_all.TOP_P}). An attempt counts as solved when it passes all of the dataset's tests.",
                         "B is the control. It plans like C, but without a second agent, so it lets us separate the effect of planning from the effect of teamwork.",
                         f"With only {data['tasks_at_k1']} tasks, a gap of less than about 10 points between two setups can be chance.",
                         f"Code and results: {link(REPOSITORY_URL, REPOSITORY_URL)}"])),
    section("2 · The three questions",
            "".join(f"<p class='answer'><b>{escape(q)}</b><br>{escape(a)}</p>" for q, a in answers),
            paragraph("Each row compares two setups on the same tasks and runs. \"Only first solved\" counts the attempts that only the first setup got right. "
                      "The p-value comes from an exact McNemar test. Below 0.05, the gap is unlikely to be chance."),
            table(["Model", "Comparison", "Pass rate", "Difference", "Only first solved", "Only second solved", "p"], test_rows)),
    section("3 · Pass rate",
            bar_chart(lambda s: s["pass_rate"] * 100, "Pass rate (%)", lambda v: f"{v:.0f}%", ylim=(0, 100), height=1.8),
            caption(f"Share of attempts that passed all tests, on single tasks (k = 1), with all {data['runs']} runs counted together.")),
    section("4 · Cost: tokens and time",
            legend_row(),
            "<div class='pair'><div>", bar_chart(per_solve, "Tokens per solved task", lambda v: f"{v:,.0f}", height=2.1, width_inches=3.4),
            caption("All tokens a setup used, divided by the number of tasks it solved."),
            "</div><div>", bar_chart(lambda s: s["gpu_seconds"], "GPU seconds per attempt", lambda v: f"{v:.1f}", height=2.1, width_inches=3.4),
            caption("GPU time per attempt. Gemma ran at a higher precision than the Qwen models, so only compare times within one model."), "</div></div>"),
    section("5 · Variance: how much is luck?",
            paragraph(f"{percent(changed)} of the results changed between runs: the same setup solved a task in one run and failed it in another, "
                      "only because of sampling. A gap of a few points between two setups can therefore be luck."),
            consistency_chart(),
            caption("How often each setup solved the same task in the three runs."),
            table(["Model", "Setup", *[f"Run {i + 1}" for i in range(data["runs"])], "All runs", "Std. dev. over runs"], variance_rows)),
    section("6 · Bigger tasks",
            paragraph("An MBPP task is one short function, and a model can write it straight away. A plan then only repeats the task. "
                      "Planning is meant for bigger jobs, where it can catch a mistake before any code exists. So we joined k tasks into one composite task. "
                      "The model has to write all k functions, and the task only counts as solved if every one of them passes."),
            paragraph("Each planning setup has its own weakness. In C, the coder gets the plan but not the reasoning behind it, so it cannot notice a bad plan. "
                      "In B, the plan and the code have to fit into one answer, and small details such as the exact function name get lost."),
            task_size_chart("pass_rate", "Whole tasks passed (%)", predicted=True),
            caption("Whole tasks solved. The dashed lines show what we would expect if each function were solved on its own, at the k = 1 rate."),
            task_size_chart("functions", "Functions passed (%)"),
            caption("Functions passed, counting each function separately.")),
    section("7 · Why attempts fail",
            paragraph("Why functions failed at k = 1. A wrong function name means the code used a different spelling, for example remove_occ "
                      "instead of remove_Occ, so the tests could not call it."),
            table(["Model", "Setup", *causes, "Functions"], cause_rows)),
    section("8 · Did planning help or hurt?",
            paragraph("For every attempt with a plan (B or C), we looked at the single agent's attempt on the same task in the same run. "
                      "If the planned attempt passed and the single agent's failed, planning won. If it was the other way round, planning lost. "
                      "Pairs where both passed or both failed are left out."),
            paragraph(f"Up to k = 3, over all models, planning won {won} times and lost {lost} times, so it lost almost twice as often as it won. "
                      f"In most lost attempts the code ran without errors but computed the wrong result. "
                      f"The planned code in these attempts was also longer, with {min(ratios_code):.1f} to {max(ratios_code):.1f} times as many lines as the single agent's code."),
            won_lost_chart(),
            paragraph("The table splits the functions in the lost attempts by why they failed."),
            table(["k", "Setup", "Won", "Lost", "Wrong result", "Crash or timeout", "Wrong or missing name", "Code length vs. A"], planning_rows)),
    section("Was the context window too small?",
            paragraph(f"No. The models can read {data['context_window']:,} tokens, and the biggest single call used {peak_context:.1f}% of that. "
                      "The table shows the largest share any call used, over all task sizes."),
            table(["Model", *[setup_name(s) for s in SETUPS], "Task sizes"], context_rows), level=3),
    section("An example: task 57",
            paragraph("Task 57 asks for the largest number that can be made from a list of digits. With a plan (B), Gemma decided to go through "
                      "the digits and append each one that was larger than the number built so far. It stuck to this plan and returned 123 instead of 321. "
                      "Without a plan (A), the same model sorted the digits in descending order and got 321."), level=3),
    section("9 · Why bigger tasks did not change the result",
            paragraph("We can only guess at the reasons. These are the ones the data points to:"),
            bullets(["The functions in a composite task do not depend on each other, so a planner has little to organise.",
                     f"Small models have little capacity to spare. With a plan on top of a long prompt, they drop details: at k = 3, "
                     f"{naming_error_share(3, 'A')}% of functions had a wrong or missing name with A, {naming_error_share(3, 'B')}% with B "
                     f"and {naming_error_share(3, 'C')}% with C.",
                     "When the plan is wrong, the model follows it anyway, as in task 57."]),
            paragraph("Before saying that agent teams do not help, we would want to:"),
            bullets(["run the same tasks and prompts on bigger models such as Qwen2.5-Coder 7B, 14B and 32B (the code already supports them);",
                     "give setup C a bigger planner and keep the small coder, because a 1B planner may not be good enough and a better plan might lead to better code;",
                     "use tasks whose parts depend on each other, such as ClassEval;",
                     f"use more tasks, since with {data['tasks_at_k1']} tasks a gap of less than about 10 points can be chance."])),
]

style = """
@page { size: A4; margin: 11mm 15mm 11mm 15mm; }
body { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 9pt; line-height: 1.4; color: #1d1d1b; margin: 0; }
h1, h2, h3 { font-family: Georgia, "DejaVu Serif", serif; font-weight: normal; color: #0c2d57; margin: 0; }
h1 { font-size: 20pt; margin-bottom: 6px; }
h2 { font-size: 13.5pt; margin: 10px 0 4px; padding-top: 5px; border-top: 1px solid #dcdcd6; }
h3 { font-size: 11pt; margin: 12px 0 4px; }
section { break-inside: avoid; page-break-inside: avoid; }
p { margin: 0 0 6px; }
.meta, .caption { color: #5f5f5a; font-size: 8.5pt; }
.answer { margin-bottom: 8px; }
img { width: 100%; display: block; margin: 4px 0 2px; }
table { width: 100%; border-collapse: collapse; font-size: 8pt; margin: 6px 0 4px; }
th { text-align: left; font-weight: 600; color: #5f5f5a; border-bottom: 1px solid #9a9a94; padding: 3px 5px; vertical-align: bottom; }
td { border-bottom: 1px solid #ececea; padding: 2px 5px; white-space: nowrap; }
td.group { vertical-align: top; border-bottom: 1px solid #c8c8c2; }
.pair { display: flex; gap: 14px; } .pair > div { flex: 1; }
.legend { font-size: 8pt; color: #5f5f5a; margin: 4px 0 0; } .legend span { display: inline-block; width: 9px; height: 9px; margin: 0 4px 0 12px; vertical-align: -1px; }
ul { margin: 0 0 6px; padding-left: 16px; }
li { margin-bottom: 3px; }
a { color: #1757ac; }
"""
with tempfile.TemporaryDirectory() as folder:
    page = Path(folder) / "report.html"
    page.write_text(f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>Do agent teams write better code?</title>"
                    f"<style>{style}</style></head><body>{''.join(body)}</body></html>", encoding="utf-8")
    subprocess.run(["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={OUT}", page.as_uri()], check=True, capture_output=True)
print("wrote", OUT)
