"""Rebuilds result files from the printed output of run_all.py, so attempts whose result files were lost
do not have to be rerun. run_all.py then resumes with whatever is still missing.

  python rebuild_from_log.py Try1-2.ipynb results              # a saved notebook's cell outputs
  python rebuild_from_log.py "results/k = 4 logs.txt" results   # a copied log

Exact from the log: model, k, setup, task, run, pass/fail, number of functions passed, output tokens,
GPU seconds. Lost: generated code, plans, which function of a composite passed, per-attempt prompt
tokens. Prompt tokens are filled with the per-setup mean printed in the summary of the same k, or k times
the k=1 mean when that k has no summary. Existing result files are never overwritten.
"""
import json
import re
import sys
from pathlib import Path

ATTEMPT = re.compile(
    r"(\S+) k=(\d+) (\w) task (\S+) run (\d+): (PASS|fail)(?: \((\d+)/(\d+) functions\))? (\d+) tok ([\d.]+)s"
)
SUMMARY_ROW = re.compile(r"\| (\S+) \| (\w) · [^|]+\| [^|]+\| [^|]+\| (\d+) \| (\d+) \| [\d.]+ \|")


def log_text(path):
    if path.suffix == ".ipynb":
        cells = json.loads(path.read_text())["cells"]
        return "\n".join("".join("".join(o["text"]) for o in c.get("outputs", []) if "text" in o) for c in cells)
    return path.read_text()


def prompt_means(text):
    """{k: {(model, setup): mean prompt tokens}} from every printed '# Results (k<k>)' table."""
    means = {}
    for section in re.split(r"^# Results \(k", text, flags=re.MULTILINE)[1:]:
        k = int(section.split(")", 1)[0])
        table = section.split("## Paired", 1)[0]
        means[k] = {(m[1], m[2]): int(m[3]) - int(m[4]) for m in SUMMARY_ROW.finditer(table)}
    return means


def rebuild(log_path, results):
    text = log_text(log_path)
    means = prompt_means(text)
    rows_by_file, composites, seen = {}, {}, set()
    for m in filter(None, map(ATTEMPT.match, text.splitlines())):
        model, k, setup, task, run, verdict, n_ok, _, out_tokens, seconds = m.groups()
        k = int(k)
        if (model, k, setup, task, run) in seen:
            continue
        seen.add((model, k, setup, task, run))
        ids = [int(i) for i in task.split("+")]
        n_ok = int(n_ok) if n_ok else int(verdict == "PASS")
        if (model, setup) in means.get(k, {}):
            prompt_tokens, estimated = means[k][model, setup], False
        else:
            prompt_tokens, estimated = k * means.get(1, {}).get((model, setup), 0), True
        row = {
            "model": model,
            "setup": setup,
            "task_id": ids[0] if k == 1 else task,
            "subtask_ids": ids,
            "subtasks_passed": [True] * n_ok + [False] * (k - n_ok),
            "run": int(run),
            "passed": verdict == "PASS",
            "error": "",
            "prompt_tokens": prompt_tokens,
            "completion_tokens": int(out_tokens),
            "gpu_seconds": float(seconds),
            "calls": [],
            "code": "",
            "reconstructed_from": log_path.name,
        }
        if estimated:
            row["prompt_tokens_estimated"] = True
        if k > 1:
            row["subtask_order_unknown"] = True
            composites.setdefault(k, [])
            if ids not in composites[k]:
                composites[k].append(ids)
        rows_by_file.setdefault((k, model), []).append(row)

    for (k, model), rows in sorted(rows_by_file.items()):
        path = results / f"k{k}" / f"{model}.jsonl"
        if path.exists():
            print(path, "already exists, left untouched")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(path, len(rows), "rows")
    for k, groups in composites.items():
        path = results / f"k{k}" / "composites.json"
        if not path.exists():
            path.write_text(json.dumps(groups))
            print(path, len(groups), "composites")


if __name__ == "__main__":
    rebuild(Path(sys.argv[1]), Path(sys.argv[2] if len(sys.argv) > 2 else "results"))
