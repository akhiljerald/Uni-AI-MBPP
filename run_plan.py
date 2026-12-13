"""Runs the whole experiment plan in priority order, on whatever GPU this machine has, within a time budget.

  python run_plan.py <MBPP+ results folder> <HumanEval+ results folder> <budget in minutes>

Both folders must exist. Each step runs run_all.py in its own process, with only the models that fit this
GPU's memory, and passes the remaining budget as --stop-after. Every finished attempt is saved at once, so
running the same command again (another session, another GPU) continues where the last run stopped; models
that did not fit here are picked up on a bigger GPU. At the end it writes the summaries and both reports.
"""

import glob
import os
import subprocess
import sys
import time

QWEN_CODER = ["qwen-coder-0.5b", "qwen-coder", "qwen-coder-3b", "qwen-coder-7b", "qwen-coder-14b", "qwen-coder-32b"]
QWEN3 = ["qwen3", "qwen3-1.7b", "qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-32b"]
SIZES = {"0.5b": 0.5, "qwen-coder": 1.5, "qwen3": 0.6, "1.7b": 1.7, "3b": 3, "4b": 4, "7b": 7, "8b": 8, "14b": 14, "32b": 32}
HERE = os.path.dirname(os.path.abspath(__file__))
RUN_ALL = os.environ.get("RUN_ALL", os.path.join(HERE, "run_all.py"))


def size_of(model):
    base = model.removesuffix("-think")
    return SIZES[base] if base in SIZES else SIZES[base.rsplit("-", 1)[-1]]


def gpu_memory_gb():
    """Total memory of all visible GPUs, or 0 without a GPU."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return 0, 0, "no GPU"
    lines = [line.split(",") for line in out.strip().splitlines()]
    return sum(float(memory) for _, memory in lines) / 1024, len(lines), ", ".join(name.strip() for name, _ in lines)


def fits(model, memory_gb):
    # bf16 weights take 2 GB per billion parameters; the rest is cache room for batched answers.
    return size_of(model) * 2 * 1.15 + 4 <= memory_gb


def run(args, minutes_left):
    command = [sys.executable, "-u", RUN_ALL, *args, "--stop-after", f"{minutes_left:.0f}"]
    print("\n>>>", " ".join(command), flush=True)
    subprocess.run(command)


def main():
    mbpp_dir, he_dir, budget = sys.argv[1], sys.argv[2], float(sys.argv[3])
    deadline = time.time() + budget * 60
    for folder in (mbpp_dir, he_dir):
        if not os.path.isdir(folder):
            sys.exit(f"STOPPED: results folder {folder!r} does not exist. Create it first.")
    memory, gpus, names = gpu_memory_gb()
    if not gpus:
        sys.exit("STOPPED: no GPU found. In Colab: Runtime > Change runtime type > a GPU.")
    has_vllm = subprocess.run([sys.executable, "-c", "import vllm"], capture_output=True).returncode == 0
    backend = ["--backend", "vllm"] if has_vllm else []
    print(f"GPU: {names} ({memory:.0f} GB in total), backend: {'vllm' if has_vllm else 'hf'}, budget {budget:g} min", flush=True)

    subprocess.run([sys.executable, RUN_ALL, "--selfcheck", "--results", mbpp_dir], check=True)
    subprocess.run([sys.executable, RUN_ALL, "--selfcheck", "--dataset", "humaneval", "--results", he_dir], check=True)

    thinking = "qwen3-8b-think" if fits("qwen3-8b", memory) else "qwen3-4b-think"
    steps = [
        ("1 Qwen2.5-Coder sizes on MBPP+", QWEN_CODER, ["--limit", "all", "--k", "1,2,3", "--results", mbpp_dir]),
        ("2 Qwen2.5-Coder sizes on HumanEval+", QWEN_CODER, ["--dataset", "humaneval", "--limit", "all", "--k", "1", "--results", he_dir]),
        ("3 Qwen3 sizes on MBPP+", QWEN3, ["--limit", "all", "--k", "1,2,3", "--results", mbpp_dir]),
        ("4 Qwen3 with thinking on MBPP+", [thinking], ["--limit", "all", "--k", "1,2", "--results", mbpp_dir]),
    ]
    skipped = []
    for title, models, args in steps:
        minutes_left = (deadline - time.time()) / 60
        if minutes_left < 5:
            print(f"\nBUDGET USED UP before step {title}. Run the same command again to continue.", flush=True)
            break
        here = [m for m in models if fits(m, memory)]
        skipped += [m for m in models if m not in here]
        print(f"\n===== STEP {title}: {', '.join(here)} =====", flush=True)
        run([*backend, "--models", ",".join(here), *args], minutes_left)
    if skipped:
        print(f"\nNeed a bigger GPU (run this same command there): {', '.join(sorted(set(skipped), key=skipped.index))}", flush=True)

    for folder, dataset in ((mbpp_dir, "mbpp"), (he_dir, "humaneval")):
        if not glob.glob(os.path.join(glob.escape(folder), "k*", "*.jsonl")):
            continue
        subprocess.run([sys.executable, RUN_ALL, "--analyze-only", "--dataset", dataset, "--results", folder])
        subprocess.run([sys.executable, os.path.join(HERE, "report.py"), folder])
    print("\nDONE. Reports: report.html in each results folder that has results.", flush=True)


if __name__ == "__main__":
    main()
