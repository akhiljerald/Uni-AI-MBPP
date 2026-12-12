# Single agent vs. agent team on MBPP+

Three setups, same model, same tasks, each run 3 times with sampling (temperature 0.7, seed per task and run):

- **A · single agent:** task → code
- **B · plan, then code:** one agent writes a plan and then the code in one answer
- **C · planner + coder:** a planner agent writes the plan; a separate coder agent writes the code

## Tasks

- **MBPP+** (EvalPlus): the hand-verified *sanitized* MBPP problems with many more hidden tests per
  problem. The first 20 test-split problems (IDs from 11) form the task pool.
- Prompts show MBPP's 3 example asserts; grading runs the full MBPP+ test (20 s timeout per function).
- **Composite tasks (`--k`):** k pool problems merged into one task ("write a module with these k
  functions"). A composite passes only if all k functions pass their MBPP+ tests. k is the difficulty knob.

How composites are chosen and verified:

- **Selection:** the pool is shuffled and dealt out in groups of k, shuffle after shuffle, with a fixed
  seed. Every problem appears about equally often, and every model gets the same composites.
- **Verification:** a group is kept only if no two problems define the same function name and the k
  reference solutions, pasted into one module, pass all k MBPP+ tests. Every composite is proven
  solvable before any model sees it. The chosen groups are saved in `results/k<k>/composites.json`.

## Run

```bash
python run_all.py --selfcheck                          # no GPU: downloads MBPP+, verifies tasks + composites
python run_all.py                                      # k=1: qwen-coder + qwen3
python run_all.py --k 2                                # 20 composites of 2 functions
python run_all.py --k 3                                # 20 composites of 3 functions
python run_all.py --rescore results/qwen-coder.jsonl   # re-grade older MBPP-graded code with MBPP+ tests
python run_all.py --models qwen-coder,qwen3,llama,gemma   # after `hf auth login` for the gated two
```

Other flags: `--runs 3`, `--limit 20` (pool size), `--composites 20`, `--setups A,B,C`, `--analyze-only`,
`--batch 16` (attempts generated together on the GPU; halved automatically if GPU memory runs out).
Runs are resumable: rerun the same command after a disconnect.

Each batch of attempts shares one sampling seed, and *GPU s / attempt* is the batch's GPU time split
evenly over its attempts.

## Run on Colab without losing results

A Colab machine's disk is wiped when the session ends. `colab_run.py` runs one (k, model, setup) step
at a time and downloads `results.zip` to your computer after each step:

```
%run colab_run.py                          # k = 1,2,3 for qwen-coder and qwen3
%run colab_run.py 1,2,3,5 qwen-coder,qwen3
```

In a new session, upload the newest downloaded zip as `results.zip` next to `colab_run.py` and `%run`
again: it unpacks it and skips every attempt that is already done.

## Output

- `results/k<k>/summary.md`, `pass_rate.png`, `cost.png`: pass rate, variance, tokens, GPU time and
  McNemar tests between the setups, per k.
- `results/scaling.md`, `scaling.png` (once k=1 and a larger k are done): pass rate against k, next to
  what k=1 predicts if the k functions were solved independently. Observed below that prediction means
  combining tasks costs more than the sum of its parts.
- `results/error_report.txt`: the copy-ready error report, if something failed.

## Run on Elwetritsch (SLURM)

```bash
./setup.sh                                   # login node: uv env, models, MBPP+, self-check
sbatch --array=0 job.sh --limit 2 --runs 1   # smoke test on one model
sbatch job.sh                                # k=1, 4 models in parallel, one V100 each
sbatch job.sh --k 3                          # composites of 3
```

Llama 3.2 and Gemma 3 are gated on Hugging Face: accept their licenses and log in with a token
(`hf auth login`) before running them.
