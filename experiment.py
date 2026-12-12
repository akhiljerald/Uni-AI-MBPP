"""Single agent vs. agent team on 20 MBPP tasks.

Setups (same model, same task text, same tests shown in every prompt):
  A  single agent: task -> code
  B  one agent plans, then codes, in a single answer
  C  planner agent writes the plan, a separate coder agent writes the code

Every (model, setup, task, run) becomes one line in the results file, so a
crashed or interrupted job resumes where it stopped.

  python experiment.py --selfcheck                 # canonical MBPP solutions must all pass
  python experiment.py --model qwen-coder --limit 2 --runs 1   # smoke test
  python experiment.py --model qwen-coder          # full run: 3 setups x 20 tasks x 3 runs
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).parent

MODELS = {
    "qwen-coder": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "qwen3": "Qwen/Qwen3-0.6B",
    "llama": "meta-llama/Llama-3.2-1B-Instruct",
    "gemma": "google/gemma-3-1b-it",
}

TEMPERATURE = 0.7  # sampling, so the 3 runs can differ and variance is measurable
TOP_P = 0.95
TEST_TIMEOUT_SECONDS = 10

CODER_SYSTEM = "You are an expert Python programmer."
PLANNER_SYSTEM = "You are a software architect. You write plans, you never write code."
PLAN_INSTRUCTION = "write a short step-by-step plan (at most 5 numbered steps)"
CODE_ONLY = "Reply with a single ```python code block and nothing else."


def task_text(task):
    tests = "\n".join(task["test_list"])
    return f"{task['prompt']}\nYour code should pass these tests:\n{tests}\n"


def prompt_single_agent(task):
    return task_text(task) + f"\nWrite the Python function. {CODE_ONLY}"


def prompt_plan_then_code(task):
    return (
        task_text(task)
        + f"\nFirst {PLAN_INSTRUCTION}. Then write the Python function in a single ```python code block."
    )


def prompt_planner(task):
    return task_text(task) + f"\nOnly {PLAN_INSTRUCTION} for solving this. Do not write any code."


def prompt_coder(task, plan):
    return (
        task_text(task)
        + f"\nA planner wrote this plan:\n{plan.strip()}\n\nFollow the plan and write the Python function. {CODE_ONLY}"
    )


def extract_code(answer):
    """Last fenced block that defines a function; falls back to an unclosed fence, then raw text."""
    blocks = re.findall(r"```(?:python|py)?[^\n]*\n(.*?)```", answer, re.DOTALL)
    with_def = [b for b in blocks if "def " in b]
    if with_def:
        return with_def[-1]
    if blocks:
        return blocks[-1]
    unclosed = re.search(r"```(?:python|py)?[^\n]*\n(.*)", answer, re.DOTALL)
    return unclosed.group(1) if unclosed else answer


def run_tests(task, code):
    """Imports the solution as a module (so a __main__ block never runs) and executes MBPP's asserts."""
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, "solution.py").write_text(code)
        test_program = "\n".join(task["test_imports"] + ["from solution import *"] + task["test_list"])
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


class Agent:
    """One chat call to the local model; reports tokens and GPU seconds."""

    def __init__(self, model_id):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        elif "gemma" in model_id:
            dtype = torch.float32  # Gemma 3 overflows in float16 (V100 has no bfloat16)
        else:
            dtype = torch.float16
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map="cuda")
        self.model.eval()

    def ask(self, system, user, max_new_tokens, seed):
        from transformers import set_seed

        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        # enable_thinking=False turns off Qwen3's hidden reasoning; other templates ignore it.
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True
        ).to(self.model.device)
        set_seed(seed)
        self.torch.cuda.synchronize()
        started = time.perf_counter()
        with self.torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
        self.torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        prompt_tokens = inputs["input_ids"].shape[1]
        new_tokens = output[0][prompt_tokens:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return {"text": text, "prompt_tokens": prompt_tokens, "completion_tokens": len(new_tokens), "seconds": seconds}


def solve(agent, setup, task, seed):
    """Returns the final answer text and the list of model calls it took."""
    if setup == "A":
        calls = [agent.ask(CODER_SYSTEM, prompt_single_agent(task), 512, seed)]
    elif setup == "B":
        calls = [agent.ask(CODER_SYSTEM, prompt_plan_then_code(task), 896, seed)]
    else:
        plan = agent.ask(PLANNER_SYSTEM, prompt_planner(task), 384, seed)
        code = agent.ask(CODER_SYSTEM, prompt_coder(task, plan["text"]), 512, seed + 1)
        calls = [plan, code]
    return calls[-1]["text"], calls


def done_keys(results_path):
    if not results_path.exists():
        return set()
    rows = [json.loads(line) for line in results_path.read_text().splitlines() if line.strip()]
    return {(r["model"], r["setup"], r["task_id"], r["run"]) for r in rows}


def selfcheck(tasks):
    failures = [t["task_id"] for t in tasks if not run_tests(t, t["code"])[0]]
    assert not failures, f"canonical solutions fail their own tests: {failures}"
    broken = {**tasks[0], "test_list": ["assert False"]}
    assert run_tests(broken, tasks[0]["code"]) == (False, "AssertionError")
    assert extract_code("plan\n```python\ndef f():\n    return 1\n```\ndone") == "def f():\n    return 1\n"
    print(f"selfcheck ok: {len(tasks)} canonical solutions pass, runner and extractor behave")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--setups", default="A,B,C")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--out", help="default: results/<model>.jsonl")
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()

    tasks = json.loads((HERE / "tasks.json").read_text())[: args.limit]
    if args.selfcheck:
        selfcheck(tasks)
        return
    if not args.model:
        parser.error("--model is required unless --selfcheck")

    results_path = Path(args.out or HERE / "results" / f"{args.model}.jsonl")
    results_path.parent.mkdir(exist_ok=True)
    finished = done_keys(results_path)
    agent = Agent(MODELS[args.model])
    for setup in args.setups.split(","):
        for task in tasks:
            for run in range(args.runs):
                key = (args.model, setup, task["task_id"], run)
                if key in finished:
                    continue
                answer, calls = solve(agent, setup, task, seed=1000 * run + task["task_id"])
                code = extract_code(answer)
                passed, error = run_tests(task, code)
                row = {
                    "model": args.model,
                    "setup": setup,
                    "task_id": task["task_id"],
                    "run": run,
                    "passed": passed,
                    "error": error,
                    "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
                    "completion_tokens": sum(c["completion_tokens"] for c in calls),
                    "gpu_seconds": round(sum(c["seconds"] for c in calls), 3),
                    "calls": calls,
                    "code": code,
                }
                with results_path.open("a") as out:
                    out.write(json.dumps(row) + "\n")
                print(
                    f"{args.model} {setup} task {task['task_id']} run {run}: "
                    f"{'PASS' if passed else 'fail'} {row['completion_tokens']} tok {row['gpu_seconds']}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
