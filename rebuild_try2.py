"""Rebuilds the k1 and k2 result files of try 2 from the per-attempt lines saved in Try1-2.ipynb, so a
fresh start does not have to rerun them. run_all.py then resumes with whatever is still missing.

  python rebuild_try2.py                     # writes results/k1 and results/k2
  python rebuild_try2.py <your folder>       # same folder you pass to run_all.py --results

Exact from the log: model, k, setup, task, run, pass/fail, number of functions passed, output tokens,
GPU seconds. Lost with the session: generated code, plans, which function of a composite passed,
prompt tokens. Prompt tokens are filled with the per-setup mean the k=1 summary printed (k=1) or
k times that mean (k=2, flagged as an estimate).
"""
import json
import re
import sys
from pathlib import Path

results = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
nb = json.loads((Path(__file__).parent / "Try1-2.ipynb").read_text())


def cell_text(i):
    return "".join("".join(o["text"]) for o in nb["cells"][i].get("outputs", []) if "text" in o)


line = re.compile(r"(\S+) k=(\d+) (\w) task (\S+) run (\d+): (PASS|fail)(?: \((\d+)/(\d+) functions\))? (\d+) tok ([\d.]+)s")
summary_row = re.compile(r"\| (\S+) \| (\w) · [^|]+\| [^|]+\| [^|]+\| (\d+) \| (\d+) \| [\d.]+ \|")

k1_text = cell_text(4)
k1_prompt_mean = {(m[1], m[2]): int(m[3]) - int(m[4]) for m in summary_row.finditer(k1_text[k1_text.index("# Results"):])}
assert len(k1_prompt_mean) == 6, k1_prompt_mean

for cell, k in ((4, 1), (5, 2)):
    folder = results / f"k{k}"
    folder.mkdir(parents=True, exist_ok=True)
    by_model = {}
    for m in filter(None, map(line.match, cell_text(cell).splitlines())):
        model, _, setup, task, run, verdict, n_ok, _, out_tokens, seconds = m.groups()
        ids = [int(i) for i in task.split("+")]
        n_ok = int(n_ok) if n_ok else int(verdict == "PASS")
        row = {
            "model": model,
            "setup": setup,
            "task_id": ids[0] if k == 1 else task,
            "subtask_ids": ids,
            "subtasks_passed": [True] * n_ok + [False] * (k - n_ok),
            "run": int(run),
            "passed": verdict == "PASS",
            "error": "",
            "prompt_tokens": k * k1_prompt_mean[model, setup],
            "completion_tokens": int(out_tokens),
            "gpu_seconds": float(seconds),
            "calls": [],
            "code": "",
            "reconstructed_from": "Try1-2.ipynb",
        }
        if k > 1:
            row["prompt_tokens_estimated"] = True
            row["subtask_order_unknown"] = True
        by_model.setdefault(model, []).append(row)
    for model, rows in by_model.items():
        if (folder / f"{model}.jsonl").exists():
            print(folder / f"{model}.jsonl", "already exists, left untouched")
            continue
        (folder / f"{model}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(folder / f"{model}.jsonl", len(rows), "rows")

composites = []
for m in filter(None, map(line.match, cell_text(5).splitlines())):
    ids = [int(i) for i in m[4].split("+")]
    if ids not in composites:
        composites.append(ids)
(results / "k2" / "composites.json").write_text(json.dumps(composites))
print("k2 composites:", len(composites))
