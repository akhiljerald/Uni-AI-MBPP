"""Single agent vs. agent team on 20 MBPP tasks: experiment, analysis and plots in one file.

Setups (same model, same task text, same tests shown in every prompt):
  A  single agent: task -> code
  B  one agent plans, then codes, in a single answer
  C  planner agent writes the plan, a separate coder agent writes the code

  python run_all.py --selfcheck                          # reference solutions pass, no GPU needed
  python run_all.py --models qwen-coder --limit 2 --runs 1   # smoke test
  python run_all.py                                       # qwen-coder + qwen3, 3 setups x 20 tasks x 3 runs
  python run_all.py --models qwen-coder,qwen3,llama,gemma # llama/gemma need `hf auth login` first
  python run_all.py --analyze-only                        # rebuild summary + plots from results/

Writes results/<model>.jsonl (resumable), results/summary.md, results/pass_rate.png, results/cost.png.
Needs: torch with CUDA, transformers>=4.56, matplotlib.
"""

import argparse
import json
import re
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from collections import defaultdict
from math import comb
from pathlib import Path

RESULTS = Path("results")

# First 20 test-split tasks (IDs 11-510) of MBPP's hand-verified sanitized set.
TASKS = json.loads(r"""
[{"task_id": 11, "prompt": "Write a python function to remove first and last occurrence of a given character from the string.", "code": "def remove_Occ(s,ch): \n    for i in range(len(s)): \n        if (s[i] == ch): \n            s = s[0 : i] + s[i + 1:] \n            break\n    for i in range(len(s) - 1,-1,-1):  \n        if (s[i] == ch): \n            s = s[0 : i] + s[i + 1:] \n            break\n    return s ", "test_imports": [], "test_list": ["assert remove_Occ(\"hello\",\"l\") == \"heo\"", "assert remove_Occ(\"abcda\",\"a\") == \"bcd\"", "assert remove_Occ(\"PHP\",\"P\") == \"H\""]}, {"task_id": 12, "prompt": "Write a function to sort a given matrix in ascending order according to the sum of its rows.", "code": "def sort_matrix(M):\n    result = sorted(M, key=sum)\n    return result", "test_imports": [], "test_list": ["assert sort_matrix([[1, 2, 3], [2, 4, 5], [1, 1, 1]])==[[1, 1, 1], [1, 2, 3], [2, 4, 5]]", "assert sort_matrix([[1, 2, 3], [-2, 4, -5], [1, -1, 1]])==[[-2, 4, -5], [1, -1, 1], [1, 2, 3]]", "assert sort_matrix([[5,8,9],[6,4,3],[2,1,4]])==[[2, 1, 4], [6, 4, 3], [5, 8, 9]]"]}, {"task_id": 14, "prompt": "Write a python function to find the volume of a triangular prism.", "code": "def find_Volume(l,b,h) : \n    return ((l * b * h) / 2) ", "test_imports": [], "test_list": ["assert find_Volume(10,8,6) == 240", "assert find_Volume(3,2,2) == 6", "assert find_Volume(1,2,1) == 1"]}, {"task_id": 16, "prompt": "Write a function to that returns true if the input string contains sequences of lowercase letters joined with an underscore and false otherwise.", "code": "import re\ndef text_lowercase_underscore(text):\n        patterns = '^[a-z]+_[a-z]+$'\n        if re.search(patterns,  text):\n                return True\n        else:\n                return False", "test_imports": [], "test_list": ["assert text_lowercase_underscore(\"aab_cbbbc\")==(True)", "assert text_lowercase_underscore(\"aab_Abbbc\")==(False)", "assert text_lowercase_underscore(\"Aaab_abbbc\")==(False)"]}, {"task_id": 17, "prompt": "Write a function that returns the perimeter of a square given its side length as input.", "code": "def square_perimeter(a):\n  perimeter=4*a\n  return perimeter", "test_imports": [], "test_list": ["assert square_perimeter(10)==40", "assert square_perimeter(5)==20", "assert square_perimeter(4)==16"]}, {"task_id": 18, "prompt": "Write a function to remove characters from the first string which are present in the second string.", "code": "NO_OF_CHARS = 256\ndef str_to_list(string): \n\ttemp = [] \n\tfor x in string: \n\t\ttemp.append(x) \n\treturn temp \ndef lst_to_string(List): \n\treturn ''.join(List) \ndef get_char_count_array(string): \n\tcount = [0] * NO_OF_CHARS \n\tfor i in string: \n\t\tcount[ord(i)] += 1\n\treturn count \ndef remove_dirty_chars(string, second_string): \n\tcount = get_char_count_array(second_string) \n\tip_ind = 0\n\tres_ind = 0\n\ttemp = '' \n\tstr_list = str_to_list(string) \n\twhile ip_ind != len(str_list): \n\t\ttemp = str_list[ip_ind] \n\t\tif count[ord(temp)] == 0: \n\t\t\tstr_list[res_ind] = str_list[ip_ind] \n\t\t\tres_ind += 1\n\t\tip_ind+=1\n\treturn lst_to_string(str_list[0:res_ind]) ", "test_imports": [], "test_list": ["assert remove_dirty_chars(\"probasscurve\", \"pros\") == 'bacuve'", "assert remove_dirty_chars(\"digitalindia\", \"talent\") == 'digiidi'", "assert remove_dirty_chars(\"exoticmiles\", \"toxic\") == 'emles'"]}, {"task_id": 19, "prompt": "Write a function to find whether a given array of integers contains any duplicate element.", "code": "def test_duplicate(arraynums):\n    nums_set = set(arraynums)    \n    return len(arraynums) != len(nums_set)     ", "test_imports": [], "test_list": ["assert test_duplicate(([1,2,3,4,5]))==False", "assert test_duplicate(([1,2,3,4, 4]))==True", "assert test_duplicate([1,1,2,2,3,3,4,4,5])==True"]}, {"task_id": 20, "prompt": "Write a function to check if the given number is woodball or not.", "code": "def is_woodall(x): \n\tif (x % 2 == 0): \n\t\treturn False\n\tif (x == 1): \n\t\treturn True\n\tx = x + 1 \n\tp = 0\n\twhile (x % 2 == 0): \n\t\tx = x/2\n\t\tp = p + 1\n\t\tif (p == x): \n\t\t\treturn True\n\treturn False", "test_imports": [], "test_list": ["assert is_woodall(383) == True", "assert is_woodall(254) == False", "assert is_woodall(200) == False"]}, {"task_id": 56, "prompt": "Write a python function to check if a given number is one less than twice its reverse.", "code": "def rev(num):    \n    rev_num = 0\n    while (num > 0):  \n        rev_num = (rev_num * 10 + num % 10) \n        num = num // 10  \n    return rev_num  \ndef check(n):    \n    return (2 * rev(n) == n + 1)  ", "test_imports": [], "test_list": ["assert check(70) == False", "assert check(23) == False", "assert check(73) == True"]}, {"task_id": 57, "prompt": "Write a python function to find the largest number that can be formed with the given list of digits.", "code": "def find_Max_Num(arr) : \n    n = len(arr)\n    arr.sort(reverse = True) \n    num = arr[0] \n    for i in range(1,n) : \n        num = num * 10 + arr[i] \n    return num ", "test_imports": [], "test_list": ["assert find_Max_Num([1,2,3]) == 321", "assert find_Max_Num([4,5,6,1]) == 6541", "assert find_Max_Num([1,2,3,9]) == 9321"]}, {"task_id": 58, "prompt": "Write a python function to check whether the given two integers have opposite sign or not.", "code": "def opposite_Signs(x,y): \n    return ((x ^ y) < 0); ", "test_imports": [], "test_list": ["assert opposite_Signs(1,-2) == True", "assert opposite_Signs(3,2) == False", "assert opposite_Signs(-10,-10) == False", "assert opposite_Signs(-2,2) == True"]}, {"task_id": 59, "prompt": "Write a function to find the nth octagonal number.", "code": "def is_octagonal(n): \n\treturn 3 * n * n - 2 * n ", "test_imports": [], "test_list": ["assert is_octagonal(5) == 65", "assert is_octagonal(10) == 280", "assert is_octagonal(15) == 645"]}, {"task_id": 61, "prompt": "Write a python function to count the number of substrings with the sum of digits equal to their length.", "code": "from collections import defaultdict\ndef count_Substrings(s):\n    n = len(s)\n    count,sum = 0,0\n    mp = defaultdict(lambda : 0)\n    mp[0] += 1\n    for i in range(n):\n        sum += ord(s[i]) - ord('0')\n        count += mp[sum - (i + 1)]\n        mp[sum - (i + 1)] += 1\n    return count", "test_imports": [], "test_list": ["assert count_Substrings('112112') == 6", "assert count_Substrings('111') == 6", "assert count_Substrings('1101112') == 12"]}, {"task_id": 62, "prompt": "Write a python function to find smallest number in a list.", "code": "def smallest_num(xs):\n  return min(xs)\n", "test_imports": [], "test_list": ["assert smallest_num([10, 20, 1, 45, 99]) == 1", "assert smallest_num([1, 2, 3]) == 1", "assert smallest_num([45, 46, 50, 60]) == 45"]}, {"task_id": 63, "prompt": "Write a function to find the maximum difference between available pairs in the given tuple list.", "code": "def max_difference(test_list):\n  temp = [abs(b - a) for a, b in test_list]\n  res = max(temp)\n  return (res) ", "test_imports": [], "test_list": ["assert max_difference([(3, 5), (1, 7), (10, 3), (1, 2)]) == 7", "assert max_difference([(4, 6), (2, 17), (9, 13), (11, 12)]) == 15", "assert max_difference([(12, 35), (21, 27), (13, 23), (41, 22)]) == 23"]}, {"task_id": 64, "prompt": "Write a function to sort a list of tuples using the second value of each tuple.", "code": "def subject_marks(subjectmarks):\n#subject_marks = [('English', 88), ('Science', 90), ('Maths', 97), ('Social sciences', 82)])\n subjectmarks.sort(key = lambda x: x[1])\n return subjectmarks", "test_imports": [], "test_list": ["assert subject_marks([('English', 88), ('Science', 90), ('Maths', 97), ('Social sciences', 82)])==[('Social sciences', 82), ('English', 88), ('Science', 90), ('Maths', 97)]", "assert subject_marks([('Telugu',49),('Hindhi',54),('Social',33)])==([('Social',33),('Telugu',49),('Hindhi',54)])", "assert subject_marks([('Physics',96),('Chemistry',97),('Biology',45)])==([('Biology',45),('Physics',96),('Chemistry',97)])"]}, {"task_id": 65, "prompt": "Write a function to flatten a list and sum all of its elements.", "code": "def recursive_list_sum(data_list):\n\ttotal = 0\n\tfor element in data_list:\n\t\tif type(element) == type([]):\n\t\t\ttotal = total + recursive_list_sum(element)\n\t\telse:\n\t\t\ttotal = total + element\n\treturn total", "test_imports": [], "test_list": ["assert recursive_list_sum(([1, 2, [3,4],[5,6]]))==21", "assert recursive_list_sum(([7, 10, [15,14],[19,41]]))==106", "assert recursive_list_sum(([10, 20, [30,40],[50,60]]))==210"]}, {"task_id": 66, "prompt": "Write a python function to count the number of positive numbers in a list.", "code": "def pos_count(list):\n  pos_count= 0\n  for num in list: \n    if num >= 0: \n      pos_count += 1\n  return pos_count ", "test_imports": [], "test_list": ["assert pos_count([1,-2,3,-4]) == 2", "assert pos_count([3,4,5,-1]) == 3", "assert pos_count([1,2,3,4]) == 4"]}, {"task_id": 67, "prompt": "Write a function to find the number of ways to partition a set of Bell numbers.", "code": "def bell_number(n):   \n    bell = [[0 for i in range(n+1)] for j in range(n+1)] \n    bell[0][0] = 1\n    for i in range(1, n+1): \n        bell[i][0] = bell[i-1][i-1]  \n        for j in range(1, i+1): \n            bell[i][j] = bell[i-1][j-1] + bell[i][j-1]   \n    return bell[n][0] ", "test_imports": [], "test_list": ["assert bell_number(2)==2", "assert bell_number(10)==115975", "assert bell_number(56)==6775685320645824322581483068371419745979053216268760300"]}, {"task_id": 68, "prompt": "Write a python function to check whether the given array is monotonic or not.", "code": "def is_Monotonic(A): \n    return (all(A[i] <= A[i + 1] for i in range(len(A) - 1)) or\n            all(A[i] >= A[i + 1] for i in range(len(A) - 1))) ", "test_imports": [], "test_list": ["assert is_Monotonic([6, 5, 4, 4]) == True", "assert is_Monotonic([1, 2, 2, 3]) == True", "assert is_Monotonic([1, 3, 2]) == False"]}]
""")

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



CURRENT_STEP = {"setup": "loading model"}


def run_model(model, setups, runs, limit):
    tasks = TASKS[:limit]
    results_path = RESULTS / f"{model}.jsonl"
    finished = done_keys(results_path)
    agent = Agent(MODELS[model])
    for setup in setups:
        for task in tasks:
            for run in range(runs):
                if (model, setup, task["task_id"], run) in finished:
                    continue
                CURRENT_STEP.update(setup=setup, task=task["task_id"], run=run)
                answer, calls = solve(agent, setup, task, seed=1000 * run + task["task_id"])
                code = extract_code(answer)
                passed, error = run_tests(task, code)
                row = {
                    "model": model,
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
                    f"{model} {setup} task {task['task_id']} run {run}: "
                    f"{'PASS' if passed else 'fail'} {row['completion_tokens']} tok {row['gpu_seconds']}s",
                    flush=True,
                )
    del agent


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
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "error_report.txt").open("a") as out:
        out.write(report + "\n")
    print(report, flush=True)


def analyze():
    rows = load_rows()
    assert rows, f"no results in {RESULTS}"
    summary = summarize(rows)
    present = {model for model, _ in summary}
    models = [m for m in MODEL_ORDER if m in present] + sorted(present - set(MODEL_ORDER))
    write_summary(rows, summary, models)
    print((RESULTS / "summary.md").read_text())
    try:
        plot(summary, models)
        print(f"plots written to {RESULTS}/")
    except ImportError:
        print("matplotlib not installed: skipped plots")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="qwen-coder,qwen3")
    parser.add_argument("--setups", default="A,B,C")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--selfcheck", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()

    if args.selfcheck:
        selfcheck(TASKS)
        assert abs(mcnemar_exact(0, 6) - 0.03125) < 1e-9 and mcnemar_exact(3, 3) == 1.0
        return
    RESULTS.mkdir(exist_ok=True)
    if not args.analyze_only:
        for model in args.models.split(","):
            CURRENT_STEP.clear()
            CURRENT_STEP["setup"] = "loading model"
            try:
                run_model(model, args.setups.split(","), args.runs, args.limit)
            except Exception as error:
                error_report(model, error)
                print(f"SKIPPED {model}; continuing with the next model", flush=True)
    CURRENT_STEP.clear()
    CURRENT_STEP["setup"] = "analysis"
    try:
        analyze()
    except Exception as error:
        error_report("analysis", error)


if __name__ == "__main__":
    main()
