"""Turns results/*.jsonl into the numbers and plots for the report.

Writes results/summary.md (tables, paired tests, disagreeing tasks) and,
when matplotlib is installed, results/pass_rate.png and results/cost.png.

  python analyze.py
"""

import json
import statistics
from collections import defaultdict
from math import comb
from pathlib import Path

HERE = Path(__file__).parent
RESULTS = HERE / "results"
SETUPS = {"A": "A · single agent", "B": "B · plan, then code", "C": "C · planner + coder"}
SETUP_COLORS = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}
MODEL_ORDER = ["qwen-coder", "qwen3", "llama", "gemma"]


def load_rows():
    rows = []
    for path in sorted(RESULTS.glob("*.jsonl")):
        rows += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return rows


def mcnemar_exact(only_first, only_second):
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = only_first + only_second
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(only_first, only_second) + 1)) / 2**n
    return min(1.0, 2 * tail)


def summarize(rows):
    """One record per (model, setup): pass rate per run, tokens and GPU time per attempt."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["model"], row["setup"])].append(row)
    summary = {}
    for (model, setup), group in groups.items():
        runs = sorted({r["run"] for r in group})
        run_rates = [statistics.mean(r["passed"] for r in group if r["run"] == run) for run in runs]
        summary[model, setup] = {
            "attempts": len(group),
            "solved": sum(r["passed"] for r in group),
            "pass_rate": statistics.mean(r["passed"] for r in group),
            "run_sd": statistics.stdev(run_rates) if len(run_rates) > 1 else 0.0,
            "run_rates": run_rates,
            "tokens": statistics.mean(r["prompt_tokens"] + r["completion_tokens"] for r in group),
            "completion_tokens": statistics.mean(r["completion_tokens"] for r in group),
            "gpu_seconds": statistics.mean(r["gpu_seconds"] for r in group),
        }
    return summary


def paired(rows, model, first, second):
    """Discordant (task, run) pairs; the same task and run index share a seed across setups."""
    outcome = {(r["setup"], r["task_id"], r["run"]): r["passed"] for r in rows if r["model"] == model}
    keys = [(t, run) for (s, t, run) in outcome if s == first and (second, t, run) in outcome]
    only_first = sum(outcome[first, t, run] and not outcome[second, t, run] for t, run in keys)
    only_second = sum(outcome[second, t, run] and not outcome[first, t, run] for t, run in keys)
    return only_first, only_second, mcnemar_exact(only_first, only_second)


def cost_per_extra_solve(summary, model, cheap, expensive):
    """Extra tokens and GPU seconds per additionally solved attempt, or None when nothing extra was solved."""
    a, b = summary[model, cheap], summary[model, expensive]
    extra_solved = b["solved"] - a["solved"]
    if extra_solved <= 0:
        return None
    extra_tokens = (b["tokens"] - a["tokens"]) * b["attempts"]
    extra_seconds = (b["gpu_seconds"] - a["gpu_seconds"]) * b["attempts"]
    return extra_tokens / extra_solved, extra_seconds / extra_solved


def disagreements(rows, model):
    """Tasks whose solve count over the runs differs between setups."""
    counts = defaultdict(lambda: defaultdict(int))
    totals = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if r["model"] == model:
            counts[r["task_id"]][r["setup"]] += r["passed"]
            totals[r["task_id"]][r["setup"]] += 1
    return {
        task: {s: f"{counts[task][s]}/{totals[task][s]}" for s in SETUPS if totals[task][s]}
        for task in sorted(counts)
        if len({counts[task][s] for s in SETUPS if totals[task][s]}) > 1
    }


def write_summary(rows, summary, models):
    lines = ["# Results", "", "Pass rate is over all attempts (20 tasks × runs); ± is the standard deviation of the per-run pass rates.", ""]
    lines += ["| Model | Setup | Pass rate | Per-run rates | Tokens / attempt | Output tokens | GPU s / attempt |", "|---|---|---|---|---|---|---|"]
    for model in models:
        for setup in SETUPS:
            s = summary.get((model, setup))
            if s:
                rates = ", ".join(f"{r:.0%}" for r in s["run_rates"])
                lines.append(
                    f"| {model} | {SETUPS[setup]} | {s['pass_rate']:.1%} ± {s['run_sd']:.1%} | {rates} "
                    f"| {s['tokens']:.0f} | {s['completion_tokens']:.0f} | {s['gpu_seconds']:.2f} |"
                )
    lines += ["", "## Paired comparison (exact McNemar on matching task + run)", ""]
    lines += ["| Model | Comparison | Only first solved | Only second solved | p | Extra tokens per extra solve | Extra GPU s per extra solve |", "|---|---|---|---|---|---|---|"]
    for model in models:
        for first, second in [("C", "A"), ("C", "B"), ("B", "A")]:
            if (model, first) in summary and (model, second) in summary:
                only_first, only_second, p = paired(rows, model, first, second)
                cost = cost_per_extra_solve(summary, model, second, first)
                cost_cells = f"{cost[0]:.0f} | {cost[1]:.2f}" if cost else "no extra solves | –"
                lines.append(f"| {model} | {first} vs {second} | {only_first} | {only_second} | {p:.3f} | {cost_cells} |")
    lines += ["", "## Tasks where the setups disagree (solved / runs)", ""]
    for model in models:
        lines += [f"**{model}**", "", "| Task | " + " | ".join(SETUPS) + " |", "|---|" + "---|" * len(SETUPS)]
        for task, cells in disagreements(rows, model).items():
            lines.append(f"| {task} | " + " | ".join(cells.get(s, "–") for s in SETUPS) + " |")
        lines.append("")
    (RESULTS / "summary.md").write_text("\n".join(lines))


def plot(summary, models):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999"})
    width = 0.26
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, setup in enumerate(SETUPS):
        xs = [m + (i - 1) * width for m in range(len(models))]
        values = [summary.get((model, setup), {}).get("pass_rate", 0) * 100 for model in models]
        errors = [summary.get((model, setup), {}).get("run_sd", 0) * 100 for model in models]
        bars = ax.bar(xs, values, width - 0.03, yerr=errors, color=SETUP_COLORS[setup], label=SETUPS[setup], ecolor="#555555", capsize=3)
        ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=10, color="#191919")
    ax.set_xticks(range(len(models)), models)
    ax.set_ylabel("Pass rate (%)")
    ax.set_ylim(0, 100)
    ax.yaxis.grid(True, color="#e5e5e5")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    fig.savefig(RESULTS / "pass_rate.png", dpi=200)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, setup in enumerate(SETUPS):
        xs = [m + (i - 1) * width for m in range(len(models))]
        values = [summary.get((model, setup), {}).get("tokens", 0) for model in models]
        bars = ax.bar(xs, values, width - 0.03, color=SETUP_COLORS[setup], label=SETUPS[setup])
        ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=10, color="#191919")
    ax.set_xticks(range(len(models)), models)
    ax.set_ylabel("Tokens per attempt (prompt + output)")
    ax.yaxis.grid(True, color="#e5e5e5")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    fig.savefig(RESULTS / "cost.png", dpi=200)


def main():
    rows = load_rows()
    assert rows, f"no results in {RESULTS}"
    summary = summarize(rows)
    present = {model for model, _ in summary}
    models = [m for m in MODEL_ORDER if m in present] + sorted(present - set(MODEL_ORDER))
    write_summary(rows, summary, models)
    print((RESULTS / "summary.md").read_text())
    try:
        plot(summary, models)
        print(f"plots written to {RESULTS}")
    except ImportError:
        print("matplotlib not installed: skipped plots")


if __name__ == "__main__":
    assert abs(mcnemar_exact(0, 6) - 0.03125) < 1e-9 and mcnemar_exact(3, 3) == 1.0
    main()
