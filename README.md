# Single agent vs. agent team on MBPP+ and HumanEval+

Three setups, same model, same tasks, each run 3 times with sampling (temperature 0.7, seed per task and run):

- **A · single agent:** task → code
- **B · plan, then code:** one agent writes a plan and then the code in one answer
- **C · planner + coder:** a planner agent writes the plan; a separate coder agent writes the code

Code layout:

| File | Role |
|---|---|
| `setups/a_single_agent.py` | Setup A |
| `setups/b_plan_then_code.py` | Setup B |
| `setups/c_planner_coder.py` | Setup C |
| `setups/common.py` | What the setups share: system prompts and how a task is shown |
| `run_all.py` | Loads tasks and model, runs the setups (3 runs each), grades the code, analyses the results |
| `report.py` | Offline HTML report of a results folder |
| `run_plan.py`, `rebuild_from_log.py`, `setup.sh`, `job.sh` | Running the extensions, recovering logs, the cluster |

The required experiment (4 models × 3 setups × 20 MBPP+ tasks × 3 runs) is the first block of `commands.txt`.
Run one setup alone with `--setups A` (or B, C).

Three axes on top of the setups:

- **Task size k:** composite tasks of k functions (`--k 1,2,3,5`).
- **Model size:** the same family from 0.5B to 32B parameters (`--models`).
- **Built-in thinking:** Qwen3 with its reasoning mode on (`qwen3-8b-think`), compared with an explicit
  planner agent.

## Tasks

- **MBPP+** (`--dataset mbpp`, default): the hand-verified *sanitized* MBPP problems with many more hidden
  tests. Prompts show MBPP's 3 example asserts.
- **HumanEval+** (`--dataset humaneval`): 164 problems; prompts show the function signature and docstring.
  Imports and helper functions the problem's prompt defines are put in front of the model's code.
- Grading always runs the full EvalPlus test, 20 s timeout per function.
- `--limit 20` (default) uses the first 20 test tasks for k=1; `--limit all` uses the whole test split.
- **Composite tasks (`--k`):** k tasks merged into one ("write a module with these k functions"). A
  composite passes only if all k functions pass. Composites always come from the first 20 tasks
  (`--composite-pool`), so they stay the same whatever `--limit` is.

How composites are chosen and verified:

- **Selection:** the pool is shuffled and dealt out in groups of k, shuffle after shuffle, with a fixed
  seed. Every problem appears about equally often, and every model gets the same composites.
- **Verification:** a group is kept only if no two problems define the same function name and the k
  reference solutions, pasted into one module, pass all k tests. Every composite is proven solvable
  before any model sees it. The chosen groups are saved in `<results>/k<k>/composites.json`.

## Models

| Name | Hugging Face model | Fits on (bf16 weights + room for batching) |
|---|---|---|
| `qwen-coder-0.5b`, `qwen-coder`, `qwen-coder-3b` | Qwen2.5-Coder 0.5B / 1.5B / 3B Instruct | any GPU (T4 and up) |
| `qwen-coder-7b` | Qwen2.5-Coder 7B Instruct | L4 24 GB, V100 32 GB and up |
| `qwen-coder-14b` | Qwen2.5-Coder 14B Instruct | A100 40 GB and up, or 2 GPUs with `--gpus 2` |
| `qwen-coder-32b` | Qwen2.5-Coder 32B Instruct | A100 80 GB, a 96 GB card, or 2+ GPUs with `--gpus` |
| `qwen3`, `qwen3-1.7b`, `qwen3-4b`, `qwen3-8b`, `qwen3-14b`, `qwen3-32b` | Qwen3 0.6B–32B | as above for the same size |
| `qwen3-…-think` | the same Qwen3 model with thinking on | as above; answers are much longer |
| `llama`, `gemma` | Llama 3.2 1B, Gemma 3 1B (gated: `hf auth login` first) | any GPU |

`qwen-coder` and `qwen3` keep their names so earlier results stay comparable. With thinking on, each call
gets 4096 extra output tokens; a thought that runs past them leaves no code and counts as a failure.

TPUs are not supported: the code runs on PyTorch with CUDA.

## Run everything with one command

```bash
python run_plan.py <MBPP+ results folder> <HumanEval+ results folder> <budget in minutes>
```

Runs the whole plan in priority order with only the models that fit this GPU, within the budget, then writes
the summaries and reports. Running it again continues where it stopped; models that did not fit are picked
up on a bigger GPU. `commands.txt` has the Colab cell.

## Run

The results folder must exist before a run: nothing starts otherwise. One folder holds one dataset.

```bash
mkdir -p results results-humaneval
python run_all.py --selfcheck                                   # no GPU: downloads MBPP+, verifies tasks + composites
python run_all.py --k 1,2,3,5                                   # qwen-coder + qwen3
python run_all.py --models qwen-coder-7b,qwen-coder-14b --backend vllm --k 1,2,3
python run_all.py --models qwen-coder-7b --backend vllm --limit all --k 1   # k=1 on the whole test split
python run_all.py --models qwen3-8b,qwen3-8b-think --backend vllm --k 1,2,3
python run_all.py --dataset humaneval --results results-humaneval --limit all --backend vllm --models qwen-coder-7b
python run_all.py --rescore results/qwen-coder.jsonl            # re-grade older MBPP-graded code with MBPP+ tests
python run_all.py --download --models qwen-coder-32b            # fill the caches ahead, no GPU needed
```

- **Backends:** `--backend hf` (default, transformers) or `--backend vllm` (several times faster for batches;
  needs `pip install vllm`). Every result row records its backend. Pass rates and tokens are comparable
  across backends; GPU seconds are not.
- **Batches:** `--batch` (16 for hf, 128 for vllm). hf halves a batch automatically if GPU memory runs out.
- **Several GPUs:** `--gpus N` splits one model over N GPUs.
- **Long prompts:** `--max-model-len 12288` (vllm) is the longest prompt plus answer in tokens; raise it for
  k=5 with thinking on.
- Other flags: `--runs 3`, `--composites 20`, `--setups A,B,C`, `--analyze-only`, `--results DIR`.

## Credits and resuming

- Every finished attempt is appended to `<results>/k<k>/<model>.jsonl` at once. Rerunning the same command
  skips everything already there, on the same machine or another one that has the folder.
- After every batch the log prints `PROGRESS … attempts saved, … min, about … min left`. Run a short smoke
  test first (`--limit 5 --runs 1 --k 1`) and read that line to estimate a model's cost.
- `--stop-after MINUTES` starts no new batch after that time and ends cleanly with the analysis. Use it to
  stay inside your Colab budget, then continue on Elwetritsch with the same results folder.
- If result files were lost but the log survived, `python rebuild_from_log.py <log or notebook> [results folder]`
  rebuilds them; it never overwrites existing result files.

## Output

- `<results>/k<k>/summary.md`, `pass_rate.png`, `cost.png`: pass rate, variance, tokens, GPU time and
  McNemar tests between the setups, per k.
- `<results>/scaling.md`, `scaling.png` (once k=1 and a larger k are done): pass rate against k, next to
  what k=1 predicts if the k functions were solved independently.
- `<results>/model_size.md` (once a family has two sizes): pass rate by model size, with the planning
  setups' gain over A in percentage points.
- `<results>/error_report.txt`: the copy-ready error report, if something failed.
- `<results>/run.log`: every log line with a timestamp (each attempt, progress, errors), appended across runs.
- Each line of `<results>/k<k>/<model>.jsonl` is one attempt: model, setup, task, run, pass/fail per function,
  error, prompt and output tokens, `gpu_seconds` (generation), `test_seconds` (grading), `finished_at`,
  backend, every model call's text, and the extracted code.
- `python report.py [results folder]` writes `report.html` into that folder: one offline page with pass rate
  and tokens against k, pass rate against model size, and the outcome of every function.

## Run on Elwetritsch (SLURM)

```bash
./setup.sh qwen-coder,qwen3,qwen-coder-7b,qwen-coder-14b       # login node: env, models, datasets, self-checks
sbatch job.sh --models qwen-coder --limit 2 --runs 1           # smoke test
sbatch job.sh --models qwen-coder-7b --k 1,2,3 --results results
sbatch --gres=gpu:v100:2 job.sh --models qwen-coder-14b --gpus 2 --k 1,2,3 --results results
```

One job per model; jobs can share a results folder. A job that hits its 8-hour limit loses nothing: submit
it again to continue. The V100 nodes run the default transformers backend (`WITH_VLLM=1 ./setup.sh` installs
vLLM, which may not support the V100). Check `sinfo` for partitions with newer GPUs.
