# Single agent vs. agent team on MBPP

Three setups, same model, same 20 MBPP tasks (sanitized set, first 20 test-split
IDs 11–68), each run 3 times with sampling (temperature 0.7, seed per task and run):

- **A · single agent:** task → code
- **B · plan, then code:** one agent writes a plan and then the code in one answer
- **C · planner + coder:** a planner agent writes the plan; a separate coder agent writes the code

Every prompt shows the task and its 3 MBPP asserts. The generated code is
imported as a module and run against those asserts (10 s timeout). Each attempt
logs pass/fail, prompt and output tokens, and GPU seconds to `results/<model>.jsonl`.

## Quickest: one file

`run_all.py` contains the tasks, all three setups, the analysis and the plots.

```bash
python run_all.py --selfcheck                 # no GPU needed
python run_all.py                             # qwen-coder + qwen3 -> results/summary.md + plots
python run_all.py --models qwen-coder,qwen3,llama,gemma   # after `hf auth login` for the gated two
```

## Run on Elwetritsch (SLURM)

```bash
./setup.sh                                   # login node: uv env, model download, self-check
sbatch --array=0 job.sh --limit 2 --runs 1   # smoke test on one model
sbatch job.sh                                # 4 models in parallel, one V100 each
.venv/bin/python analyze.py                  # results/summary.md, pass_rate.png, cost.png
```

## Run on Google Colab (GPU runtime)

```bash
!python experiment.py --selfcheck
!python experiment.py --model qwen-coder     # likewise qwen3, llama, gemma
!python analyze.py
```

Llama 3.2 and Gemma 3 are gated on Hugging Face: accept their licenses and log in
with a token (`hf auth login`) before running them.
