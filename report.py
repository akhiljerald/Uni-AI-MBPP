"""Reads the result files that run_all.py wrote and computes everything make_pdf.py puts into the report PDF:
pass rates, paired tests, run-to-run variance, failure causes, planning versus the single agent and context use."""

import re
import statistics
from collections import Counter, defaultdict

import run_all

CAUSES = ["Wrong answer", "Wrong function name", "Function missing", "Syntax error", "Timeout",
          "Other runtime error", "Unknown (rebuilt from log)"]
COMPARISONS = [("C", "A"), ("C", "B"), ("B", "A")]
CONTEXT_WINDOW_TOKENS = 32768
COMMENT_STARTS = ("#", '"' * 3, "'" * 3)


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


def code_lines(code):
    return sum(1 for line in code.splitlines() if line.strip() and not line.strip().startswith(COMMENT_STARTS))


def planning_versus_single_agent(k, rows):
    attempts = {(row["model"], row["setup"], str(row["task_id"]), row["run"]): row for row in rows}
    entries = []
    for setup in ("B", "C"):
        lost, won, length_ratios, causes = 0, 0, [], Counter()
        for (model, row_setup, task, run), row in attempts.items():
            single = attempts.get((model, "A", task, run))
            if row_setup != setup or single is None or not row["calls"]:
                continue
            if single["passed"] and not row["passed"]:
                lost += 1
                causes.update(failure_causes(row))
                length_ratios.append(code_lines(row["code"]) / max(1, code_lines(single["code"])))
            if row["passed"] and not single["passed"]:
                won += 1
        if lost or won:
            entries.append({"k": k, "setup": setup, "lost": lost, "won": won, "causes": dict(causes),
                            "length_ratio": statistics.median(length_ratios) if length_ratios else None})
    return entries


def context_use(k, rows):
    calls = defaultdict(list)
    for row in rows:
        for call in row["calls"]:
            calls[row["model"], row["setup"]].append(100 * (call["prompt_tokens"] + call["completion_tokens"]) / CONTEXT_WINDOW_TOKENS)
    return [{"model": model, "setup": setup, "k": k, "mean": statistics.mean(used), "max": max(used)}
            for (model, setup), used in calls.items()]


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
        "planning": [entry for k, rows in rows_by_k.items() for entry in planning_versus_single_agent(k, rows)],
        "context": [entry for k, rows in rows_by_k.items() for entry in context_use(k, rows)],
        "context_window": CONTEXT_WINDOW_TOKENS,
    }
