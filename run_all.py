"""Single agent vs. agent team on MBPP+ or HumanEval+, alone (k=1) or merged into composite tasks of k functions.

Setups (same model, same task text in every prompt):
  A  single agent: task -> code
  B  one agent plans, then codes, in a single answer
  C  planner agent writes the plan, a separate coder agent writes the code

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
from math import comb, prod
from pathlib import Path

RESULTS = Path("results")
DATASETS = {  # local copies of the Hugging Face datasets, made on first use
    "mbpp": ("evalplus/mbppplus", Path("mbppplus.json")),
    "humaneval": ("evalplus/humanevalplus", Path("humanevalplus.json")),
}
TEST_SPLIT = range(11, 511)  # MBPP's test split; IDs 1-10 are its few-shot examples
COMPOSITE_SEED = 2026  # fixed, so every model and every rerun gets the same composite tasks

# name -> (Hugging Face id, family, billions of parameters). "qwen-coder" and "qwen3" keep their names so
# earlier results stay comparable. Append "-think" to a Qwen3 name to run it with thinking on (no ":", which
# Windows does not allow in the result file names).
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
THINKING_TOKENS = 4096  # extra output budget per call when thinking is on; a cut-off thought yields no code


def model_spec(name):
    """(Hugging Face id, family, size, thinking) for a model name like "qwen3-8b" or "qwen3-8b-think"."""
    thinking = name.endswith("-think")
    base = name.removesuffix("-think")
    if base not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {', '.join(MODELS)} (Qwen3 also as <name>-think)")
    if thinking and MODELS[base][1] != "Qwen3":
        raise ValueError(f"{name!r}: only Qwen3 models have a thinking mode")
    hub_id, family, size = MODELS[base]
    return hub_id, family + (" (thinking)" if thinking else ""), size, thinking

TEMPERATURE = 0.7  # sampling, so the 3 runs can differ and variance is measurable
TOP_P = 0.95
TEST_TIMEOUT_SECONDS = 20  # per function; MBPP+ runs many more inputs than MBPP's 3 asserts

CODER_SYSTEM = "You are an expert Python programmer."
PLANNER_SYSTEM = "You are a software architect. You write plans, you never write code."
CODE_ONLY = "Reply with a single ```python code block and nothing else."


def load_tasks(dataset):
    """Test tasks of either dataset in one shape: task_id, dataset, prompt, test_list (example asserts shown
    to the model; empty for HumanEval+), code (reference solution), test_imports, test (the EvalPlus test
    program) and solution_prefix (what the task's own prompt defines before the function: imports and
    helpers; it is put in front of the model's code)."""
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
        task_id = int(str(row["task_id"]).split("/")[-1])  # accepts 11, "Mbpp/11" and "HumanEval/11"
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
    return sorted(tasks, key=lambda t: t["task_id"])


def defined_names(code):
    return re.findall(r"^(?:def|class) (\w+)", code, re.MULTILINE)


def make_composites(pool, k, count):
    """Groups of k different tasks, dealt from repeated shuffles of the pool so every task appears about
    equally often. A group is kept only if no function names clash and the k reference solutions,
    pasted into one module, pass all k EvalPlus tests: every composite is proven solvable."""
    rng = random.Random(COMPOSITE_SEED + k)
    composites, seen, deck = [], set(), []
    for _ in range(100 * count):
        if len(composites) == count:
            break
        if len(deck) < k:
            deck = rng.sample(pool, len(pool))  # leftovers of the previous shuffle are dropped
        group, deck = deck[:k], deck[k:]
        ids = frozenset(t["task_id"] for t in group)
        names = [name for t in group for name in defined_names(t["code"])]
        if ids in seen or len(names) != len(set(names)):
            continue
        reference = "\n\n".join(t["code"] for t in group)
        if all(run_tests(t, reference)[0] for t in group):
            seen.add(ids)
            composites.append(group)
    assert len(composites) == count, f"only {len(composites)} valid composites of {k} from a pool of {len(pool)}"
    return composites


def task_groups(pool, composite_pool, k, count):
    """k=1: each pool task alone. k>1: composites from the composite pool, cached in
    <results>/k<k>/composites.json so every run and the report use the same ones."""
    if k == 1:
        return [[task] for task in pool]
    cache = RESULTS / f"k{k}" / "composites.json"
    by_id = {t["task_id"]: t for t in composite_pool}
    if cache.exists():
        saved = json.loads(cache.read_text())
        if len(saved) == count and all(i in by_id for ids in saved for i in ids):
            return [[by_id[i] for i in ids] for ids in saved]
    composites = make_composites(composite_pool, k, count)
    cache.parent.mkdir(exist_ok=True)
    cache.write_text(json.dumps([[t["task_id"] for t in group] for group in composites]))
    return composites


def group_id(group):
    return group[0]["task_id"] if len(group) == 1 else "+".join(str(t["task_id"]) for t in group)


def describe(task):
    if task["dataset"] == "humaneval":
        return f"Complete this Python function:\n```python\n{task['prompt'].strip()}\n```\n"
    tests = "\n".join(task["test_list"])
    return f"{task['prompt']}\nYour code should pass these tests:\n{tests}\n"


def task_text(group):
    if len(group) == 1:
        return describe(group[0])
    parts = [f"Write a Python module with the following {len(group)} functions.\n"]
    parts += [f"Function {i}: {describe(task)}" for i, task in enumerate(group, 1)]
    return "\n".join(parts)


def deliverable(group):
    return "the Python function" if len(group) == 1 else f"all {len(group)} Python functions in one module"


def plan_instruction(group):
    steps = "at most 5 numbered steps" if len(group) == 1 else "at most 5 numbered steps per function"
    return f"write a short step-by-step plan ({steps})"


def prompt_single_agent(group):
    return task_text(group) + f"\nWrite {deliverable(group)}. {CODE_ONLY}"


def prompt_plan_then_code(group):
    return (
        task_text(group)
        + f"\nFirst {plan_instruction(group)}. Then write {deliverable(group)} in a single ```python code block."
    )


def prompt_planner(group):
    return task_text(group) + f"\nOnly {plan_instruction(group)} for solving this. Do not write any code."


def prompt_coder(group, plan):
    return (
        task_text(group)
        + f"\nA planner wrote this plan:\n{plan.strip()}\n\nFollow the plan and write {deliverable(group)}. {CODE_ONLY}"
    )


def extract_code(answer):
    """All fenced blocks that define a function, in order (later definitions win); falls back to an
    unclosed fence, then raw text. Composite answers often split the functions over several blocks."""
    blocks = re.findall(r"```(?:python|py)?[^\n]*\n(.*?)```", answer, re.DOTALL)
    with_def = [b for b in blocks if "def " in b]
    if with_def:
        return "\n\n".join(with_def)
    if blocks:
        return blocks[-1]
    unclosed = re.search(r"```(?:python|py)?[^\n]*\n(.*)", answer, re.DOTALL)
    return unclosed.group(1) if unclosed else answer


def run_tests(task, code):
    """Imports the solution as a module (so a __main__ block never runs) and executes the EvalPlus test."""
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
        return torch.float32  # Gemma 3 overflows in float16
    return torch.float16  # T4 and V100 only emulate bfloat16, which is slower


def chat_text(tokenizer, system, user, thinking):
    # enable_thinking switches Qwen3's reasoning on or off; other templates ignore it.
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        add_generation_prompt=True,
        enable_thinking=thinking,
        tokenize=False,
    )


def split_thinking(text):
    """(answer, thought) of a model reply; a thought cut off by the token limit leaves no answer."""
    if "</think>" in text:
        thought, _, answer = text.partition("</think>")
        return answer.strip(), thought.replace("<think>", "").strip()
    if "<think>" in text:
        return "", text.replace("<think>", "").strip()
    return text, ""


def reply(text, prompt_tokens, completion_tokens, seconds):
    answer, thought = split_thinking(text)
    result = {"text": answer, "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "seconds": seconds}
    if thought:
        result["thinking"] = thought
    return result


class Agent:
    """Batched chat calls through Hugging Face transformers; reports tokens and GPU seconds per answer."""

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
        """One answer per prompt in `users`; halves the batch and retries when the GPU runs out of memory."""
        try:
            return self.generate(system, users, max_new_tokens, seed)
        except self.torch.cuda.OutOfMemoryError:
            if len(users) == 1:
                raise
            self.torch.cuda.empty_cache()
            half = len(users) // 2
            return self.ask(system, users[:half], max_new_tokens, seed) + self.ask(system, users[half:], max_new_tokens, seed + 1)

    def generate(self, system, users, max_new_tokens, seed):
        from transformers import set_seed

        texts = [chat_text(self.tokenizer, system, user, self.thinking) for user in users]
        # The chat template already wrote any BOS token into the text.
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
            answers.append(reply(self.tokenizer.decode(row[:length], skip_special_tokens=True), prompt_tokens, length, seconds))
        return answers

    def synchronize(self):
        if self.model.device.type == "cuda":
            self.torch.cuda.synchronize()


class VLLMAgent:
    """Batched chat calls through vLLM, which schedules a whole batch far faster than transformers."""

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

        # Token ids, not text: vLLM would otherwise add a second BOS token to templates that already have one.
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
            reply(out.outputs[0].text, len(prompt["prompt_token_ids"]), len(out.outputs[0].token_ids), seconds)
            for prompt, out in zip(prompts, outputs)
        ]


BACKENDS = {"hf": Agent, "vllm": VLLMAgent}


def solve(agent, setup, groups, seed):
    """Model calls for a batch of tasks of equal size k: one list of calls per task, last call holds the code."""
    k = len(groups[0])
    extra = THINKING_TOKENS if agent.thinking else 0
    if setup == "A":
        return [[r] for r in agent.ask(CODER_SYSTEM, [prompt_single_agent(g) for g in groups], 512 * k + extra, seed)]
    if setup == "B":
        return [[r] for r in agent.ask(CODER_SYSTEM, [prompt_plan_then_code(g) for g in groups], 896 * k + extra, seed)]
    plans = agent.ask(PLANNER_SYSTEM, [prompt_planner(g) for g in groups], 384 * k + extra, seed)
    codes = agent.ask(CODER_SYSTEM, [prompt_coder(g, p["text"]) for g, p in zip(groups, plans)], 512 * k + extra, seed + 1)
    return [[plan, code] for plan, code in zip(plans, codes)]


def done_keys(results_path):
    if not results_path.exists():
        return set()
    rows = [json.loads(line) for line in results_path.read_text().splitlines() if line.strip()]
    return {(r["model"], r["setup"], r["task_id"], r["run"]) for r in rows}


def mcnemar_exact(only_first, only_second):
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = only_first + only_second
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(only_first, only_second) + 1)) / 2**n
    return min(1.0, 2 * tail)


def selfcheck(pool, composite_pool, composites):
    started = time.perf_counter()
    with ThreadPoolExecutor() as executor:
        passed = list(executor.map(lambda t: run_tests(t, t["code"])[0], pool))
    failures = [t["task_id"] for t, ok in zip(pool, passed) if not ok]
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
    """Family by family, small to large, thinking variants after their base model; unknown names last."""
    order = list(MODELS)

    def key(name):
        base = name.removesuffix("-think")
        return (order.index(base) if base in order else len(order), name.endswith("-think"), name)

    return sorted(present, key=key)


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
    """Discordant (task, run) pairs: attempts of two setups on the same task and run index."""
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
        for task in sorted(counts, key=str)
        if len({counts[task][s] for s in SETUPS if totals[task][s]}) > 1
    }


def write_summary(rows, summary, models, folder):
    lines = [f"# Results ({folder.name})", "", "Pass rate is over all attempts (tasks × runs); ± is the standard deviation of the per-run pass rates.", ""]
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
    (folder / "summary.md").write_text("\n".join(lines))


def pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999"})
    return plt


def plot(summary, models, folder):
    plt = pyplot()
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
    """Per (model, setup, k): observed pass rate, share of functions that pass, and the pass rate k=1
    predicts if the k functions were solved independently (product of their k=1 solve rates)."""
    single = defaultdict(list)
    for r in rows_by_k[1]:
        single[r["model"], r["setup"], r["task_id"]].append(r["passed"])
    table = {}
    for k, rows in rows_by_k.items():
        groups = defaultdict(list)
        for r in rows:
            groups[r["model"], r["setup"]].append(r)
        for (model, setup), group in groups.items():
            predictions = [
                prod(statistics.mean(single[model, setup, i]) for i in r["subtask_ids"])
                for r in group
                if all((model, setup, i) in single for i in r["subtask_ids"])
            ]
            table[model, setup, k] = {
                "observed": statistics.mean(r["passed"] for r in group),
                "functions": statistics.mean(statistics.mean(r["subtasks_passed"]) for r in group),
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
                s = table.get((model, setup, k))
                if s:
                    predicted = f"{s['predicted']:.1%}" if s["predicted"] is not None and k > 1 else "–"
                    lines.append(f"| {model} | {SETUPS[setup]} | {k} | {s['attempts']} | {s['observed']:.1%} | {s['functions']:.1%} | {predicted} |")
    (RESULTS / "scaling.md").write_text("\n".join(lines))

    plt = pyplot()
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
            ax.plot([k for k, _ in points], [s["observed"] * 100 for _, s in points], "-o", color=SETUP_COLORS[setup], label=SETUPS[setup])
            predicted = [(k, s["predicted"]) for k, s in points if s["predicted"] is not None]
            ax.plot([k for k, _ in predicted], [p * 100 for _, p in predicted], "--", color=SETUP_COLORS[setup], alpha=0.6)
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
    """Pass rate per family, size, k and setup, with the planning setups' gain over A in points."""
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
            rates = {s: summary[model, s]["pass_rate"] for s in SETUPS if (model, s) in summary}
            families[family].append((size, model, k, rates))
    shown = {f: entries for f, entries in families.items() if len({size for size, *_ in entries}) > 1}
    if not shown:
        return False
    for family, entries in shown.items():
        for size, model, k, rates in sorted(entries):
            cells = [f"{rates[s]:.1%}" if s in rates else "–" for s in SETUPS]
            gains = [f"{(rates[s] - rates['A']) * 100:+.1f}" if s in rates and "A" in rates else "–" for s in ("B", "C")]
            lines.append(f"| {family} | {size:g}B | {model} | {k} | " + " | ".join(cells + gains) + " |")
    (RESULTS / "model_size.md").write_text("\n".join(lines))
    return True


def rescore(paths, tasks):
    """Re-grades code saved by an earlier run with the MBPP+ tests; shows passes the 3 MBPP asserts let through."""
    by_id = {t["task_id"]: t for t in tasks}
    counts = defaultdict(lambda: {"attempts": 0, "mbpp": 0, "plus": 0, "false_pass": 0})
    missing = set()
    for path in paths:
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        for i, r in enumerate(rows, 1):
            task = by_id.get(r["task_id"])
            if task is None:
                missing.add(r["task_id"])
                continue
            plus = run_tests(task, r["code"])[0]
            c = counts[r["model"], r["setup"]]
            c["attempts"] += 1
            c["mbpp"] += r["passed"]
            c["plus"] += plus
            c["false_pass"] += r["passed"] and not plus
            if i % 30 == 0:
                print(f"{path}: {i}/{len(rows)} re-graded", flush=True)
    lines = [
        "# Earlier results re-graded with MBPP+ tests",
        "",
        "| Model | Setup | Attempts | Passed MBPP (3 asserts) | Passed MBPP+ | Passed MBPP but fail MBPP+ |",
        "|---|---|---|---|---|---|",
    ]
    for (model, setup), c in sorted(counts.items()):
        lines.append(f"| {model} | {SETUPS[setup]} | {c['attempts']} | {c['mbpp']} | {c['plus']} | {c['false_pass']} |")
    if missing:
        lines += ["", f"Not in MBPP+ (skipped): tasks {sorted(missing)}"]
    (RESULTS / "rescore.md").write_text("\n".join(lines))
    print("\n".join(lines))


CURRENT_STEP = {"setup": "loading model"}


def grade(batch, codes):
    """MBPP+ results per attempt and function; tests run in parallel, each in its own subprocess."""
    jobs = [(i, task, code) for i, ((group, _), code) in enumerate(zip(batch, codes)) for task in group]
    with ThreadPoolExecutor() as pool:
        outcomes = list(pool.map(lambda job: run_tests(job[1], job[2]), jobs))
    results = [[] for _ in batch]
    for (i, _, _), outcome in zip(jobs, outcomes):
        results[i].append(outcome)
    return results


LOADED_AGENT = {}
AGENT_OPTIONS = {"backend": "hf", "gpus": 1, "max_model_len": 12288}
DEADLINE = [None]  # wall-clock time after which no new batch starts (--stop-after)


class TimeUp(Exception):
    """The --stop-after budget is used up; everything finished so far is saved."""


def agent_for(model):
    """Keeps one model on the GPU across k values; loading another model releases the previous one."""
    if model not in LOADED_AGENT:
        LOADED_AGENT.clear()
        hub_id, _, _, thinking = model_spec(model)
        backend = BACKENDS[AGENT_OPTIONS["backend"]]
        LOADED_AGENT[model] = backend(hub_id, thinking, AGENT_OPTIONS["gpus"], AGENT_OPTIONS["max_model_len"])
    return LOADED_AGENT[model]


def run_model(model, setups, runs, groups, folder, batch_size):
    results_path = folder / f"{model}.jsonl"
    finished = done_keys(results_path)
    pending = {
        setup: [(g, run) for g in groups for run in range(runs) if (model, setup, group_id(g), run) not in finished]
        for setup in setups
    }
    total = sum(len(p) for p in pending.values())
    k = len(groups[0])
    if not total:
        print(f"{model} k={k} {','.join(setups)}: all attempts already done", flush=True)
        return
    agent = agent_for(model)
    done, started = 0, time.perf_counter()
    for setup in setups:
        for start in range(0, len(pending[setup]), batch_size):
            if DEADLINE[0] is not None and time.time() > DEADLINE[0]:
                raise TimeUp
            batch = pending[setup][start : start + batch_size]
            first_group, first_run = batch[0]
            CURRENT_STEP.update(setup=setup, task=group_id(first_group), run=first_run, batch=len(batch))
            seed = 1000 * first_run + sum(t["task_id"] for t in first_group)
            all_calls = solve(agent, setup, [group for group, _ in batch], seed)
            codes = [extract_code(calls[-1]["text"]) for calls in all_calls]
            for (group, run), calls, code, results in zip(batch, all_calls, codes, grade(batch, codes)):
                task_id = group_id(group)
                passed = all(ok for ok, _ in results)
                errors = [f"{t['task_id']}: {error}" for t, (ok, error) in zip(group, results) if not ok]
                row = {
                    "model": model,
                    "setup": setup,
                    "task_id": task_id,
                    "subtask_ids": [t["task_id"] for t in group],
                    "subtasks_passed": [ok for ok, _ in results],
                    "run": run,
                    "passed": passed,
                    "error": "; ".join(errors) if len(group) > 1 else results[0][1],
                    "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
                    "completion_tokens": sum(c["completion_tokens"] for c in calls),
                    "gpu_seconds": round(sum(c["seconds"] for c in calls), 3),
                    "backend": AGENT_OPTIONS["backend"],
                    "calls": calls,
                    "code": code,
                }
                with results_path.open("a") as out:
                    out.write(json.dumps(row) + "\n")
                functions = f" ({sum(row['subtasks_passed'])}/{len(group)} functions)" if len(group) > 1 else ""
                print(
                    f"{model} k={len(group)} {setup} task {task_id} run {run}: "
                    f"{'PASS' if passed else 'fail'}{functions} {row['completion_tokens']} tok {row['gpu_seconds']}s",
                    flush=True,
                )
            done += len(batch)
            minutes = (time.perf_counter() - started) / 60
            print(
                f"PROGRESS {model} k={k}: {done}/{total} attempts saved, {minutes:.1f} min, "
                f"about {minutes / done * (total - done):.0f} min left for this model and k",
                flush=True,
            )


def error_report(model, error):
    """Short, hand-copyable report of one failure: environment, failing step, traceback tail."""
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
    print(report, flush=True)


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
            print("matplotlib not installed: skipped plots")
    assert rows_by_k, f"no results in {RESULTS}/k*/"
    if 1 in rows_by_k and len(rows_by_k) > 1:
        try:
            write_scaling(scaling_table(rows_by_k))
        except ImportError:
            print("matplotlib not installed: skipped scaling plot")
        print((RESULTS / "scaling.md").read_text())
    if write_model_size(rows_by_k):
        print((RESULTS / "model_size.md").read_text())
    print(f"summaries and plots written under {RESULTS}/")


def download(models):
    """Fills the Hugging Face cache with the models' weights and writes both dataset files; no GPU needed."""
    from huggingface_hub import snapshot_download

    for dataset in DATASETS:
        print(f"{dataset}: {len(load_tasks(dataset))} test tasks", flush=True)
    for model in models:
        hub_id = model_spec(model)[0]
        print(f"downloading {hub_id}", flush=True)
        snapshot_download(hub_id, ignore_patterns=["*.gguf", "original/*", "*.pth"])


def check_results_folder(dataset):
    """Stops unless the results folder exists and holds no results of another dataset."""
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
    print(f"results folder: {RESULTS.resolve()} ({dataset})", flush=True)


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
    AGENT_OPTIONS.update(backend=args.backend, gpus=args.gpus, max_model_len=args.max_model_len)
    batch = args.batch or (128 if args.backend == "vllm" else 16)
    if args.stop_after is not None:
        DEADLINE[0] = time.time() + args.stop_after * 60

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
            except TimeUp:
                stopped = True
                break
            except Exception as error:
                error_report(f"{model} k={k}", error)
                print(f"SKIPPED {model} k={k}; continuing", flush=True)
        LOADED_AGENT.clear()
        if stopped:
            print(
                f"STOPPED after {args.stop_after:g} minutes (--stop-after). Every finished attempt is saved in "
                f"{RESULTS}; rerun the same command, here or elsewhere with that folder, to continue.",
                flush=True,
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
