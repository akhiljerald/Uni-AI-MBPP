"""Single agent vs. agent team on MBPP+ or HumanEval+, alone (k=1) or merged into composite tasks of k functions.

Setups (same model, same task text in every prompt), one module each in setups/:
  A  setups/a_single_agent.py    single agent: task -> code
  B  setups/b_plan_then_code.py  one agent plans, then codes, in a single answer
  C  setups/c_planner_coder.py   planner agent writes the plan, a separate coder agent writes the code
This file loads the tasks and the model, runs the setups, grades the code and analyses the results.

Tasks come from EvalPlus: MBPP+ (the hand-verified sanitized MBPP problems with many more hidden tests) or
HumanEval+. MBPP+ prompts show MBPP's 3 example asserts; HumanEval+ prompts show the function signature and
docstring. Grading always runs the full EvalPlus test. A composite task of size k asks for k functions in one
module and passes only if every one of them passes its test.

The results folder (--results, default ./results) must already exist: nothing runs otherwise, so results
never land on a path nobody watches. One folder holds one dataset. Every finished attempt is appended to
<results>/k<k>/<model>.jsonl at once, and a rerun of the same command skips every attempt already there.

  python run_all.py --download --models qwen-coder-7b           # models + datasets into the caches, no GPU
  python run_all.py --selfcheck                                 # reference solutions pass, composites verified
  python run_all.py --k 1,2,3,5                                 # qwen-coder + qwen3, several k, each model loaded once
  python run_all.py --models qwen-coder-7b,qwen-coder-14b --backend vllm --k 1,2,3
  python run_all.py --models qwen3-8b,qwen3-8b-think --setups A,C   # Qwen3 with thinking off and on
  python run_all.py --limit all --k 1                           # k=1 on the whole test split
  python run_all.py --dataset humaneval --results results-humaneval --limit all
  python run_all.py --stop-after 120                            # stop cleanly after 2 hours; rerun to continue
  python run_all.py --rescore results/qwen-coder.jsonl          # re-grade MBPP-graded code with MBPP+ tests
  python run_all.py --analyze-only                              # rebuild every summary and plot

Writes <results>/k<k>/summary.md + plots, <results>/scaling.md + scaling.png once k=1 and a larger k are
done, and <results>/model_size.md once a family has two sizes. Needs: torch with CUDA, transformers>=4.56,
datasets, matplotlib; vllm for --backend vllm.

Attempts are generated in batches (--batch) because one answer at a time leaves the GPU mostly idle.
GPU seconds per attempt are a batch's generation time split evenly over its attempts.
"""

import argparse
import json
import logging
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from math import comb, prod
from pathlib import Path

from setups import SOLVERS

RESULTS = Path("results")
log = logging.getLogger("agent_team")
DATASETS = {
    "mbpp": ("evalplus/mbppplus", Path("mbppplus.json")),
    "humaneval": ("evalplus/humanevalplus", Path("humanevalplus.json")),
}
TEST_SPLIT = range(11, 511)
COMPOSITE_SEED = 2026

THINKING_TOKENS = 4096
MODELS = {
    "qwen-coder-0.5b": ("Qwen/Qwen2.5-Coder-0.5B-Instruct", "Qwen2.5-Coder", 0.5),
    "qwen-coder": ("Qwen/Qwen2.5-Coder-1.5B-Instruct", "Qwen2.5-Coder", 1.5),
    "qwen-coder-3b": ("Qwen/Qwen2.5-Coder-3B-Instruct", "Qwen2.5-Coder", 3),
    "qwen-coder-7b": ("Qwen/Qwen2.5-Coder-7B-Instruct", "Qwen2.5-Coder", 7),
    "qwen-coder-14b": ("Qwen/Qwen2.5-Coder-14B-Instruct", "Qwen2.5-Coder", 14),
    "qwen-coder-32b": ("Qwen/Qwen2.5-Coder-32B-Instruct", "Qwen2.5-Coder", 32),
    "qwen3": ("Qwen/Qwen3-0.6B", "Qwen3", 0.6),
    "qwen3-1.7b": ("Qwen/Qwen3-1.7B", "Qwen3", 1.7),
    "qwen3-4b": ("Qwen/Qwen3-4B", "Qwen3", 4),
    "qwen3-8b": ("Qwen/Qwen3-8B", "Qwen3", 8),
    "qwen3-14b": ("Qwen/Qwen3-14B", "Qwen3", 14),
    "qwen3-32b": ("Qwen/Qwen3-32B", "Qwen3", 32),
    "llama": ("meta-llama/Llama-3.2-1B-Instruct", "Llama 3.2", 1),
    "gemma": ("google/gemma-3-1b-it", "Gemma 3", 1),
}


def model_spec(name):
    thinking = name.endswith("-think")
    base = name.removesuffix("-think")
    if base not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {', '.join(MODELS)} (Qwen3 also as <name>-think)")
    if thinking and MODELS[base][1] != "Qwen3":
        raise ValueError(f"{name!r}: only Qwen3 models have a thinking mode")
    hub_id, family, size = MODELS[base]
    return hub_id, family + (" (thinking)" if thinking else ""), size, thinking

TEMPERATURE = 0.7
TOP_P = 0.95
TEST_TIMEOUT_SECONDS = 20

def load_tasks(dataset):
    hub_name, path = DATASETS[dataset]
    if not path.exists():
        from datasets import load_dataset

        fields = {
            "mbpp": ["task_id", "prompt", "code", "test_imports", "test_list", "test"],
            "humaneval": ["task_id", "prompt", "canonical_solution", "entry_point", "test"],
        }[dataset]
        rows = [{field: row[field] for field in fields} for row in load_dataset(hub_name, split="test")]
        path.write_text(json.dumps(rows))
    rows = json.loads(path.read_text())
    tasks = []
    for row in rows:
        task_id = int(str(row["task_id"]).split("/")[-1])
        if dataset == "mbpp":
            if task_id in TEST_SPLIT:
                tasks.append({**row, "task_id": task_id, "dataset": dataset, "solution_prefix": ""})
            continue
        start = row["prompt"].find(f"def {row['entry_point']}(")
        tasks.append({
            "task_id": task_id,
            "dataset": dataset,
            "prompt": row["prompt"],
            "test_list": [],
            "code": row["prompt"] + row["canonical_solution"],
            "test_imports": [],
            "test": f"{row['test']}\ncheck({row['entry_point']})",
            "solution_prefix": row["prompt"][:start] if start > 0 else "",
        })
    return sorted(tasks, key=lambda task: task["task_id"])


def defined_names(code):
    return re.findall(r"^(?:def|class) (\w+)", code, re.MULTILINE)


def make_composites(pool, k, count):
    rng = random.Random(COMPOSITE_SEED + k)
    composites, seen, deck = [], set(), []
    for _ in range(100 * count):
        if len(composites) == count:
            break
        if len(deck) < k:
            deck = rng.sample(pool, len(pool))
        group, deck = deck[:k], deck[k:]
        ids = frozenset(task["task_id"] for task in group)
        names = [name for task in group for name in defined_names(task["code"])]
        if ids in seen or len(names) != len(set(names)):
            continue
        reference = "\n\n".join(task["code"] for task in group)
        if all(run_tests(task, reference)[0] for task in group):
            seen.add(ids)
            composites.append(group)
    assert len(composites) == count, f"only {len(composites)} valid composites of {k} from a pool of {len(pool)}"
    return composites


def task_groups(pool, composite_pool, k, count):
    if k == 1:
        return [[task] for task in pool]
    cache = RESULTS / f"k{k}" / "composites.json"
    by_id = {task["task_id"]: task for task in composite_pool}
    if cache.exists():
        saved = json.loads(cache.read_text())
        if len(saved) == count and all(task_id in by_id for ids in saved for task_id in ids):
            return [[by_id[task_id] for task_id in ids] for ids in saved]
    composites = make_composites(composite_pool, k, count)
    cache.parent.mkdir(exist_ok=True)
    cache.write_text(json.dumps([[task["task_id"] for task in group] for group in composites]))
    return composites


def group_id(group):
    return group[0]["task_id"] if len(group) == 1 else "+".join(str(task["task_id"]) for task in group)


def extract_code(answer):
    blocks = re.findall(r"```(?:python|py)?[^\n]*\n(.*?)```", answer, re.DOTALL)
    with_def = [block for block in blocks if "def " in block]
    if with_def:
        return "\n\n".join(with_def)
    if blocks:
        return blocks[-1]
    unclosed = re.search(r"```(?:python|py)?[^\n]*\n(.*)", answer, re.DOTALL)
    return unclosed.group(1) if unclosed else answer


def run_tests(task, code):
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, "solution.py").write_text(task["solution_prefix"] + "\n" + code)
        test_program = "\n".join(task["test_imports"] + ["from solution import *", task["test"]])
        Path(folder, "check.py").write_text(test_program)
        try:
            finished = subprocess.run(
                [sys.executable, "check.py"],
                cwd=folder,
                capture_output=True,
                text=True,
                timeout=TEST_TIMEOUT_SECONDS,
                stdin=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
    if finished.returncode == 0:
        return True, ""
    error_lines = finished.stderr.strip().splitlines()
    return False, error_lines[-1][:300] if error_lines else f"exit code {finished.returncode}"


def model_dtype(model_id, torch):
    if torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    if "gemma" in model_id:
        return torch.float32
    return torch.float16


def chat_text(tokenizer, system, user, thinking):
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        add_generation_prompt=True,
        enable_thinking=thinking,
        tokenize=False,
    )


def split_thinking(text):
    if "</think>" in text:
        thought, _, answer = text.partition("</think>")
        return answer.strip(), thought.replace("<think>", "").strip()
    if "<think>" in text:
        return "", text.replace("<think>", "").strip()
    return text, ""


def model_reply(text, prompt_tokens, completion_tokens, seconds):
    answer, thought = split_thinking(text)
    result = {"text": answer, "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "seconds": seconds}
    if thought:
        result["thinking"] = thought
    return result


class Agent:

    def __init__(self, model_id, thinking=False, gpus=1, max_model_len=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch, self.thinking = torch, thinking
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=model_dtype(model_id, torch), device_map="auto" if gpus > 1 else "cuda"
        )
        self.model.eval()
        eos = self.model.generation_config.eos_token_id
        self.stop_ids = set(eos if isinstance(eos, list) else [eos]) | {self.tokenizer.pad_token_id}

    def ask(self, system, users, max_new_tokens, seed):
        if self.thinking:
            max_new_tokens += THINKING_TOKENS
        return self.ask_with_memory_retry(system, users, max_new_tokens, seed)

    def ask_with_memory_retry(self, system, users, max_new_tokens, seed):
        try:
            return self.generate(system, users, max_new_tokens, seed)
        except self.torch.cuda.OutOfMemoryError:
            if len(users) == 1:
                raise
            self.torch.cuda.empty_cache()
            half = len(users) // 2
            first = self.ask_with_memory_retry(system, users[:half], max_new_tokens, seed)
            return first + self.ask_with_memory_retry(system, users[half:], max_new_tokens, seed + 1)

    def generate(self, system, users, max_new_tokens, seed):
        from transformers import set_seed

        texts = [chat_text(self.tokenizer, system, user, self.thinking) for user in users]
        inputs = self.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
        set_seed(seed)
        self.synchronize()
        started = time.perf_counter()
        with self.torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        self.synchronize()
        seconds = (time.perf_counter() - started) / len(users)
        answers = []
        for prompt_tokens, row in zip(inputs["attention_mask"].sum(dim=1).tolist(), output[:, inputs["input_ids"].shape[1] :].tolist()):
            length = next((i + 1 for i, token in enumerate(row) if token in self.stop_ids), len(row))
            answers.append(model_reply(self.tokenizer.decode(row[:length], skip_special_tokens=True), prompt_tokens, length, seconds))
        return answers

    def synchronize(self):
        if self.model.device.type == "cuda":
            self.torch.cuda.synchronize()


class VLLMAgent:

    def __init__(self, model_id, thinking=False, gpus=1, max_model_len=12288):
        import torch
        from vllm import LLM

        self.thinking, self.max_model_len = thinking, max_model_len
        self.llm = LLM(
            model=model_id,
            dtype=str(model_dtype(model_id, torch)).removeprefix("torch."),
            tensor_parallel_size=gpus,
            max_model_len=max_model_len,
            gpu_memory_utilization=0.9,
            seed=0,
        )
        self.tokenizer = self.llm.get_tokenizer()

    def ask(self, system, users, max_new_tokens, seed):
        from vllm import SamplingParams

        if self.thinking:
            max_new_tokens += THINKING_TOKENS

        prompts = [
            {"prompt_token_ids": self.tokenizer(chat_text(self.tokenizer, system, user, self.thinking), add_special_tokens=False)["input_ids"]}
            for user in users
        ]
        params = [
            SamplingParams(
                temperature=TEMPERATURE,
                top_p=TOP_P,
                seed=seed + i,
                max_tokens=max(1, min(max_new_tokens, self.max_model_len - len(prompt["prompt_token_ids"]))),
            )
            for i, prompt in enumerate(prompts)
        ]
        started = time.perf_counter()
        outputs = self.llm.generate(prompts, params, use_tqdm=False)
        seconds = (time.perf_counter() - started) / len(users)
        return [
            model_reply(out.outputs[0].text, len(prompt["prompt_token_ids"]), len(out.outputs[0].token_ids), seconds)
            for prompt, out in zip(prompts, outputs)
        ]


BACKENDS = {"hf": Agent, "vllm": VLLMAgent}


def finished_attempt_keys(results_path):
    if not results_path.exists():
        return set()
    rows = [json.loads(line) for line in results_path.read_text().splitlines() if line.strip()]
    return {(row["model"], row["setup"], row["task_id"], row["run"]) for row in rows}


def mcnemar_exact(only_first, only_second):
    n = only_first + only_second
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(only_first, only_second) + 1)) / 2**n
    return min(1.0, 2 * tail)


def selfcheck(pool, composite_pool, composites):
    started = time.perf_counter()
    with ThreadPoolExecutor() as executor:
        passed = list(executor.map(lambda task: run_tests(task, task["code"])[0], pool))
    failures = [task["task_id"] for task, ok in zip(pool, passed) if not ok]
    assert not failures, f"reference solutions fail their own tests: {failures}"
    broken = {**pool[0], "test": "assert False"}
    assert run_tests(broken, pool[0]["code"]) == (False, "AssertionError")
    two_blocks = "plan\n```python\ndef f():\n    return 1\n```\nand\n```python\ndef g():\n    return 2\n```"
    assert extract_code(two_blocks) == "def f():\n    return 1\n\n\ndef g():\n    return 2\n"
    assert split_thinking("<think>\nhmm\n</think>\n\nok") == ("ok", "hmm")
    assert split_thinking("<think>\nstill thinking") == ("", "still thinking")
    assert split_thinking("plain") == ("plain", "")
    assert abs(mcnemar_exact(0, 6) - 0.03125) < 1e-9 and mcnemar_exact(3, 3) == 1.0
    built = {k: len(task_groups(pool, composite_pool, k, composites)) for k in (2, 3)}
    print(
        f"selfcheck ok in {time.perf_counter() - started:.0f}s: {len(pool)} {pool[0]['dataset']} tasks "
        f"({pool[0]['task_id']}..{pool[-1]['task_id']}) pass with their reference solutions; "
        f"verified composites per k: {built}; runner, extractor, thinking split and McNemar behave"
    )


SETUPS = {"A": "A · single agent", "B": "B · plan, then code", "C": "C · planner + coder"}
SETUP_COLORS = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}


def load_rows(folder):
    rows = []
    for path in sorted(folder.glob("*.jsonl")):
        rows += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return rows


def ordered_models(present):
    order = list(MODELS)

    def key(name):
        base = name.removesuffix("-think")
        return (order.index(base) if base in order else len(order), name.endswith("-think"), name)

    return sorted(present, key=key)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["model"], row["setup"])].append(row)
    summary = {}
    for (model, setup), group in groups.items():
        runs = sorted({row["run"] for row in group})
        run_rates = [statistics.mean(row["passed"] for row in group if row["run"] == run) for run in runs]
        summary[model, setup] = {
            "attempts": len(group),
            "solved": sum(row["passed"] for row in group),
            "pass_rate": statistics.mean(row["passed"] for row in group),
            "run_sd": statistics.stdev(run_rates) if len(run_rates) > 1 else 0.0,
            "run_rates": run_rates,
            "tokens": statistics.mean(row["prompt_tokens"] + row["completion_tokens"] for row in group),
            "completion_tokens": statistics.mean(row["completion_tokens"] for row in group),
            "gpu_seconds": statistics.mean(row["gpu_seconds"] for row in group),
        }
    return summary


def discordant_pairs(rows, model, first, second):
    outcome = {(row["setup"], row["task_id"], row["run"]): row["passed"] for row in rows if row["model"] == model}
    keys = [(task_id, run) for (setup, task_id, run) in outcome if setup == first and (second, task_id, run) in outcome]
    only_first = sum(outcome[first, task_id, run] and not outcome[second, task_id, run] for task_id, run in keys)
    only_second = sum(outcome[second, task_id, run] and not outcome[first, task_id, run] for task_id, run in keys)
    return only_first, only_second, mcnemar_exact(only_first, only_second)


def cost_per_extra_solve(summary, model, cheap, expensive):
    cheap_stats, expensive_stats = summary[model, cheap], summary[model, expensive]
    extra_solved = expensive_stats["solved"] - cheap_stats["solved"]
    if extra_solved <= 0:
        return None
    extra_tokens = (expensive_stats["tokens"] - cheap_stats["tokens"]) * expensive_stats["attempts"]
    extra_seconds = (expensive_stats["gpu_seconds"] - cheap_stats["gpu_seconds"]) * expensive_stats["attempts"]
    return extra_tokens / extra_solved, extra_seconds / extra_solved


def disagreements(rows, model):
    counts = defaultdict(lambda: defaultdict(int))
    totals = defaultdict(lambda: defaultdict(int))
    for row in rows:
        if row["model"] == model:
            counts[row["task_id"]][row["setup"]] += row["passed"]
            totals[row["task_id"]][row["setup"]] += 1
    return {
        task: {setup: f"{counts[task][setup]}/{totals[task][setup]}" for setup in SETUPS if totals[task][setup]}
        for task in sorted(counts, key=str)
        if len({counts[task][setup] for setup in SETUPS if totals[task][setup]}) > 1
    }


def write_summary(rows, summary, models, folder):
    lines = [f"# Results ({folder.name})", "", "Pass rate is over all attempts (tasks × runs); ± is the standard deviation of the per-run pass rates.", ""]
    lines += ["| Model | Setup | Pass rate | Per-run rates | Tokens / attempt | Output tokens | GPU s / attempt |", "|---|---|---|---|---|---|---|"]
    for model in models:
        for setup in SETUPS:
            stats = summary.get((model, setup))
            if stats:
                rates = ", ".join(f"{rate:.0%}" for rate in stats["run_rates"])
                lines.append(
                    f"| {model} | {SETUPS[setup]} | {stats['pass_rate']:.1%} ± {stats['run_sd']:.1%} | {rates} "
                    f"| {stats['tokens']:.0f} | {stats['completion_tokens']:.0f} | {stats['gpu_seconds']:.2f} |"
                )
    lines += ["", "## Paired comparison (exact McNemar on matching task + run)", ""]
    lines += ["| Model | Comparison | Only first solved | Only second solved | p | Extra tokens per extra solve | Extra GPU s per extra solve |", "|---|---|---|---|---|---|---|"]
    for model in models:
        for first, second in [("C", "A"), ("C", "B"), ("B", "A")]:
            if (model, first) in summary and (model, second) in summary:
                only_first, only_second, p_value = discordant_pairs(rows, model, first, second)
                cost = cost_per_extra_solve(summary, model, second, first)
                cost_cells = f"{cost[0]:.0f} | {cost[1]:.2f}" if cost else "no extra solves | –"
                lines.append(f"| {model} | {first} vs {second} | {only_first} | {only_second} | {p_value:.3f} | {cost_cells} |")
    lines += ["", "## Tasks where the setups disagree (solved / runs)", ""]
    for model in models:
        lines += [f"**{model}**", "", "| Task | " + " | ".join(SETUPS) + " |", "|---|" + "---|" * len(SETUPS)]
        for task, cells in disagreements(rows, model).items():
            lines.append(f"| {task} | " + " | ".join(cells.get(stats, "–") for stats in SETUPS) + " |")
        lines.append("")
    (folder / "summary.md").write_text("\n".join(lines))


def load_pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999"})
    return plt


def plot(summary, models, folder):
    plt = load_pyplot()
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
    fig.savefig(folder / "pass_rate.png", dpi=200)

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
    fig.savefig(folder / "cost.png", dpi=200)


def scaling_table(rows_by_k):
    single = defaultdict(list)
    for row in rows_by_k[1]:
        single[row["model"], row["setup"], row["task_id"]].append(row["passed"])
    table = {}
    for k, rows in rows_by_k.items():
        groups = defaultdict(list)
        for row in rows:
            groups[row["model"], row["setup"]].append(row)
        for (model, setup), group in groups.items():
            predictions = [
                prod(statistics.mean(single[model, setup, task_id]) for task_id in row["subtask_ids"])
                for row in group
                if all((model, setup, task_id) in single for task_id in row["subtask_ids"])
            ]
            table[model, setup, k] = {
                "observed": statistics.mean(row["passed"] for row in group),
                "functions": statistics.mean(statistics.mean(row["subtasks_passed"]) for row in group),
                "predicted": statistics.mean(predictions) if predictions else None,
                "attempts": len(group),
            }
    return table


def write_scaling(table):
    models = ordered_models({m for m, _, _ in table})
    ks = sorted({k for _, _, k in table})
    lines = [
        "# Pass rate as tasks grow (composite tasks of k functions)",
        "",
        "Observed: share of attempts where all k functions pass. Functions: share of single functions that pass.",
        "Independent: what k=1 predicts if the k functions were solved independently (product of their k=1 solve rates).",
        "Observed below Independent means combining tasks costs more than the sum of its parts.",
        "",
        "| Model | Setup | k | Attempts | Observed | Functions | Independent |",
        "|---|---|---|---|---|---|---|",
    ]
    for model in models:
        for setup in SETUPS:
            for k in ks:
                stats = table.get((model, setup, k))
                if stats:
                    predicted = f"{stats['predicted']:.1%}" if stats["predicted"] is not None and k > 1 else "–"
                    lines.append(f"| {model} | {SETUPS[setup]} | {k} | {stats['attempts']} | {stats['observed']:.1%} | {stats['functions']:.1%} | {predicted} |")
    (RESULTS / "scaling.md").write_text("\n".join(lines))

    plt = load_pyplot()
    columns = min(4, len(models))
    rows = -(-len(models) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 4.5 * rows), squeeze=False)
    for ax in axes.flat[len(models) :]:
        ax.set_visible(False)
    for ax, model in zip(axes.flat, models):
        for setup in SETUPS:
            points = [(k, table[model, setup, k]) for k in ks if (model, setup, k) in table]
            if not points:
                continue
            ax.plot([k for k, _ in points], [stats["observed"] * 100 for _, stats in points], "-o", color=SETUP_COLORS[setup], label=SETUPS[setup])
            predicted = [(k, stats["predicted"]) for k, stats in points if stats["predicted"] is not None]
            ax.plot([k for k, _ in predicted], [predicted_rate * 100 for _, predicted_rate in predicted], "--", color=SETUP_COLORS[setup], alpha=0.6)
        ax.set_title(model)
        ax.set_xlabel("k (functions per task)")
        ax.set_xticks(ks)
        ax.set_ylim(0, 100)
        ax.yaxis.grid(True, color="#e5e5e5")
    for row in axes:
        row[0].set_ylabel("Pass rate (%)")
    axes[0][0].legend(frameon=False, fontsize=10)
    fig.suptitle("solid: observed    dashed: predicted from k=1 if the k functions were independent", fontsize=11, color="#555555")
    fig.tight_layout()
    fig.savefig(RESULTS / "scaling.png", dpi=200)


def write_model_size(rows_by_k):
    lines = [
        "# Pass rate by model size",
        "",
        "Pass rate: share of attempts where all k functions pass. B-A and C-A: gain of the planning setups",
        "over the single agent, in percentage points (positive = planning helps).",
        "",
        "| Family | Size | Model | k | A | B | C | B-A | C-A |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    families = defaultdict(list)
    for k, rows in sorted(rows_by_k.items()):
        summary = summarize(rows)
        for model in ordered_models({m for m, _ in summary}):
            try:
                _, family, size, _ = model_spec(model)
            except ValueError:
                continue
            rates = {setup: summary[model, setup]["pass_rate"] for setup in SETUPS if (model, setup) in summary}
            families[family].append((size, model, k, rates))
    shown = {f: entries for f, entries in families.items() if len({size for size, *_ in entries}) > 1}
    if not shown:
        return False
    for family, entries in shown.items():
        for size, model, k, rates in sorted(entries):
            cells = [f"{rates[setup]:.1%}" if setup in rates else "–" for setup in SETUPS]
            gains = [f"{(rates[setup] - rates['A']) * 100:+.1f}" if setup in rates and "A" in rates else "–" for setup in ("B", "C")]
            lines.append(f"| {family} | {size:g}B | {model} | {k} | " + " | ".join(cells + gains) + " |")
    (RESULTS / "model_size.md").write_text("\n".join(lines))
    return True


def rescore(paths, tasks):
    by_id = {task["task_id"]: task for task in tasks}
    counts = defaultdict(lambda: {"attempts": 0, "mbpp": 0, "plus": 0, "false_pass": 0})
    missing = set()
    for path in paths:
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        for row_number, row in enumerate(rows, 1):
            task = by_id.get(row["task_id"])
            if task is None:
                missing.add(row["task_id"])
                continue
            plus = run_tests(task, row["code"])[0]
            count = counts[row["model"], row["setup"]]
            count["attempts"] += 1
            count["mbpp"] += row["passed"]
            count["plus"] += plus
            count["false_pass"] += row["passed"] and not plus
            if row_number % 30 == 0:
                print(f"{path}: {row_number}/{len(rows)} re-graded", flush=True)
    lines = [
        "# Earlier results re-graded with MBPP+ tests",
        "",
        "| Model | Setup | Attempts | Passed MBPP (3 asserts) | Passed MBPP+ | Passed MBPP but fail MBPP+ |",
        "|---|---|---|---|---|---|",
    ]
    for (model, setup), count in sorted(counts.items()):
        lines.append(f"| {model} | {SETUPS[setup]} | {count['attempts']} | {count['mbpp']} | {count['plus']} | {count['false_pass']} |")
    if missing:
        lines += ["", f"Not in MBPP+ (skipped): tasks {sorted(missing)}"]
    (RESULTS / "rescore.md").write_text("\n".join(lines))
    print("\n".join(lines))


CURRENT_STEP = {"setup": "loading model"}
LOADED_AGENT = {}
AGENT_OPTIONS = {"backend": "hf", "gpus": 1, "max_model_len": 12288}
STOP_AT = {"time": None}


class StopTimeReached(Exception):
    pass


def load_agent(model):
    if model not in LOADED_AGENT:
        LOADED_AGENT.clear()
        hub_id, _, _, thinking = model_spec(model)
        backend = BACKENDS[AGENT_OPTIONS["backend"]]
        LOADED_AGENT[model] = backend(hub_id, thinking, AGENT_OPTIONS["gpus"], AGENT_OPTIONS["max_model_len"])
    return LOADED_AGENT[model]


def pending_attempts(model, setups, runs, groups, results_path):
    finished = finished_attempt_keys(results_path)
    return {
        setup: [(group, run) for group in groups for run in range(runs) if (model, setup, group_id(group), run) not in finished]
        for setup in setups
    }


def grade_batch(batch, codes):
    started = time.perf_counter()
    jobs = [(index, task, code) for index, ((group, _), code) in enumerate(zip(batch, codes)) for task in group]
    with ThreadPoolExecutor() as executor:
        outcomes = list(executor.map(lambda job: run_tests(job[1], job[2]), jobs))
    results = [[] for _ in batch]
    for (index, _, _), outcome in zip(jobs, outcomes):
        results[index].append(outcome)
    return results, (time.perf_counter() - started) / len(batch)


def attempt_row(model, setup, group, run, calls, code, test_results, test_seconds):
    errors = [f"{task['task_id']}: {error}" for task, (ok, error) in zip(group, test_results) if not ok]
    return {
        "model": model,
        "setup": setup,
        "task_id": group_id(group),
        "subtask_ids": [task["task_id"] for task in group],
        "subtasks_passed": [ok for ok, _ in test_results],
        "run": run,
        "passed": all(ok for ok, _ in test_results),
        "error": "; ".join(errors) if len(group) > 1 else test_results[0][1],
        "prompt_tokens": sum(call["prompt_tokens"] for call in calls),
        "completion_tokens": sum(call["completion_tokens"] for call in calls),
        "gpu_seconds": round(sum(call["seconds"] for call in calls), 3),
        "test_seconds": round(test_seconds, 3),
        "backend": AGENT_OPTIONS["backend"],
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "calls": calls,
        "code": code,
    }


def save_attempt(results_path, row):
    with results_path.open("a") as out:
        out.write(json.dumps(row) + "\n")
    functions = len(row["subtask_ids"])
    functions_passed = f" ({sum(row['subtasks_passed'])}/{functions} functions)" if functions > 1 else ""
    log.info(
        f"{row['model']} k={functions} {row['setup']} task {row['task_id']} run {row['run']}: "
        f"{'PASS' if row['passed'] else 'fail'}{functions_passed} {row['completion_tokens']} tok {row['gpu_seconds']}s"
    )


def log_progress(model, k, saved, total, started):
    minutes = (time.perf_counter() - started) / 60
    log.info(
        f"PROGRESS {model} k={k}: {saved}/{total} attempts saved, {minutes:.1f} min, "
        f"about {minutes / saved * (total - saved):.0f} min left for this model and k"
    )


def run_model(model, setups, runs, groups, folder, batch_size):
    results_path = folder / f"{model}.jsonl"
    pending = pending_attempts(model, setups, runs, groups, results_path)
    total = sum(len(attempts) for attempts in pending.values())
    k = len(groups[0])
    if not total:
        log.info(f"{model} k={k} {','.join(setups)}: all attempts already done")
        return
    agent = load_agent(model)
    saved, started = 0, time.perf_counter()
    for setup in setups:
        for start in range(0, len(pending[setup]), batch_size):
            if STOP_AT["time"] is not None and time.time() > STOP_AT["time"]:
                raise StopTimeReached
            batch = pending[setup][start : start + batch_size]
            first_group, first_run = batch[0]
            CURRENT_STEP.update(setup=setup, task=group_id(first_group), run=first_run, batch=len(batch))
            seed = 1000 * first_run + sum(task["task_id"] for task in first_group)
            all_calls = SOLVERS[setup](agent, [group for group, _ in batch], seed)
            codes = [extract_code(calls[-1]["text"]) for calls in all_calls]
            all_test_results, test_seconds = grade_batch(batch, codes)
            for (group, run), calls, code, test_results in zip(batch, all_calls, codes, all_test_results):
                save_attempt(results_path, attempt_row(model, setup, group, run, calls, code, test_results, test_seconds))
            saved += len(batch)
            log_progress(model, k, saved, total, started)


def error_report(model, error):
    try:
        import torch
        import transformers

        versions = f"torch {torch.__version__}, transformers {transformers.__version__}"
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO CUDA GPU"
    except Exception as import_error:
        versions, gpu = f"import failed: {import_error!r}", "unknown"
    lines = [
        "===== ERROR REPORT (copy these lines) =====",
        f"python {sys.version.split()[0]}, {versions}",
        f"gpu: {gpu}",
        f"model: {model}, last step: {CURRENT_STEP}",
        f"error: {type(error).__name__}: {str(error)[:300]}",
        *traceback.format_exception(error)[-8:],
        "===========================================",
    ]
    report = "\n".join(line.rstrip() for line in lines)
    with (RESULTS / "error_report.txt").open("a") as out:
        out.write(report + "\n")
    log.error(report)


def analyze():
    rows_by_k = {}
    for folder in sorted(RESULTS.glob("k*"), key=lambda f: int(f.name[1:]) if f.name[1:].isdigit() else 0):
        rows = load_rows(folder)
        if not rows:
            continue
        rows_by_k[int(folder.name[1:])] = rows
        summary = summarize(rows)
        models = ordered_models({model for model, _ in summary})
        write_summary(rows, summary, models, folder)
        print((folder / "summary.md").read_text())
        try:
            plot(summary, models, folder)
        except ImportError:
            log.info("matplotlib not installed: skipped plots")
    assert rows_by_k, f"no results in {RESULTS}/k*/"
    if 1 in rows_by_k and len(rows_by_k) > 1:
        try:
            write_scaling(scaling_table(rows_by_k))
        except ImportError:
            log.info("matplotlib not installed: skipped scaling plot")
        print((RESULTS / "scaling.md").read_text())
    if write_model_size(rows_by_k):
        print((RESULTS / "model_size.md").read_text())
    log.info(f"summaries and plots written under {RESULTS}/")


def download(models):
    from huggingface_hub import snapshot_download

    for dataset in DATASETS:
        print(f"{dataset}: {len(load_tasks(dataset))} test tasks", flush=True)
    for model in models:
        hub_id = model_spec(model)[0]
        print(f"downloading {hub_id}", flush=True)
        snapshot_download(hub_id, ignore_patterns=["*.gguf", "original/*", "*.pth"])


def check_results_folder(dataset):
    if not RESULTS.is_dir():
        sys.exit(
            f"STOPPED: results folder {RESULTS.resolve()} does not exist. Create it first "
            f"(mkdir -p '{RESULTS}') or fix --results, so results go where you expect."
        )
    marker = RESULTS / "dataset.txt"
    saved = marker.read_text().strip() if marker.exists() else ("mbpp" if any(RESULTS.glob("k*/*.jsonl")) else None)
    if saved and saved != dataset:
        sys.exit(f"STOPPED: {RESULTS.resolve()} holds {saved} results; use another --results folder for {dataset}.")
    marker.write_text(dataset)


def setup_logging():
    log.handlers.clear()
    log.setLevel(logging.INFO)
    log.propagate = False
    formatter = logging.Formatter("%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(RESULTS / "run.log", encoding="utf-8")):
        handler.setFormatter(formatter)
        log.addHandler(handler)


def main():
    global RESULTS
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="qwen-coder,qwen3", help=f"comma-separated; choose from {', '.join(MODELS)}")
    parser.add_argument("--setups", default="A,B,C")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--dataset", choices=list(DATASETS), default="mbpp")
    parser.add_argument("--limit", default="20", help="k=1 tasks: the first N test tasks, or 'all'")
    parser.add_argument("--composite-pool", type=int, default=20, help="composites are built from the first N tasks")
    parser.add_argument("--k", default="1", help="functions per task, one value or a list like 1,2,3,5")
    parser.add_argument("--composites", type=int, default=20, help="number of composite tasks when k > 1")
    parser.add_argument("--backend", choices=list(BACKENDS), default="hf", help="hf = transformers, vllm = faster")
    parser.add_argument("--batch", type=int, help="attempts generated together (default 16 for hf, 128 for vllm)")
    parser.add_argument("--gpus", type=int, default=1, help="GPUs to split one model over (vllm: tensor parallel)")
    parser.add_argument("--max-model-len", type=int, default=12288, help="vllm: longest prompt + answer in tokens")
    parser.add_argument("--stop-after", type=float, metavar="MINUTES", help="start no new batch after this; rerun to continue")
    parser.add_argument("--results", default="results", help="existing folder for result files, summaries and plots")
    parser.add_argument("--download", action="store_true", help="only download the models and datasets")
    parser.add_argument("--selfcheck", action="store_true")
    parser.add_argument("--rescore", nargs="+", metavar="JSONL")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    models = args.models.split(",")
    try:
        for model in models:
            model_spec(model)
    except ValueError as error:
        sys.exit(f"STOPPED: {error}")
    if args.download:
        return download(models)
    RESULTS = Path(args.results)
    check_results_folder(args.dataset)
    setup_logging()
    log.info(f"results folder: {RESULTS.resolve()} ({args.dataset}); command: {' '.join(sys.argv[1:])}")
    AGENT_OPTIONS.update(backend=args.backend, gpus=args.gpus, max_model_len=args.max_model_len)
    batch = args.batch or (128 if args.backend == "vllm" else 16)
    if args.stop_after is not None:
        STOP_AT["time"] = time.time() + args.stop_after * 60

    CURRENT_STEP["setup"] = f"loading {args.dataset}"
    try:
        tasks = load_tasks(args.dataset)
        pool = tasks if args.limit == "all" else tasks[: int(args.limit)]
        composite_pool = tasks[: args.composite_pool]
        if args.selfcheck:
            CURRENT_STEP["setup"] = "selfcheck"
            return selfcheck(pool, composite_pool, args.composites)
        if args.rescore:
            CURRENT_STEP["setup"] = "rescore"
            return rescore(args.rescore, tasks)
        groups_by_k = {}
        if not args.analyze_only:
            for k in [int(value) for value in args.k.split(",")]:
                CURRENT_STEP["setup"] = f"building k={k} tasks"
                (RESULTS / f"k{k}").mkdir(exist_ok=True)
                groups_by_k[k] = task_groups(pool, composite_pool, k, args.composites)
    except Exception as error:
        error_report("setup", error)
        sys.exit(1)

    stopped = False
    for model in models if groups_by_k else []:
        for k, groups in groups_by_k.items():
            CURRENT_STEP.clear()
            CURRENT_STEP.update(setup="loading model", k=k)
            try:
                run_model(model, args.setups.split(","), args.runs, groups, RESULTS / f"k{k}", batch)
            except StopTimeReached:
                stopped = True
                break
            except Exception as error:
                error_report(f"{model} k={k}", error)
                log.info(f"SKIPPED {model} k={k}; continuing")
        LOADED_AGENT.clear()
        if stopped:
            log.info(
                f"STOPPED after {args.stop_after:g} minutes (--stop-after). Every finished attempt is saved in "
                f"{RESULTS}; rerun the same command, here or elsewhere with that folder, to continue."
            )
            break
    CURRENT_STEP.clear()
    CURRENT_STEP["setup"] = "analysis"
    try:
        analyze()
    except Exception as error:
        error_report("analysis", error)


if __name__ == "__main__":
    main()
