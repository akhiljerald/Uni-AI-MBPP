# Single agent vs. agent team for code generation

Can a small model write better code when one agent plans and another one writes the code? We compare three
setups with the same model, the same tasks and the same random seeds. Only the instructions change.

- **A · single agent:** the agent writes the code.
- **B · plan, then code:** one agent writes a plan and then the code, in the same answer.
- **C · planner + coder:** a planner agent writes the plan and hands it to a separate coder agent.

The findings are in [Jerald_AkhilTarun_432582_Report.pdf](Jerald_AkhilTarun_432582_Report.pdf).

## What is in this repository

| File | Role |
|---|---|
| `setups/a_single_agent.py` | Setup A |
| `setups/b_plan_then_code.py` | Setup B |
| `setups/c_planner_coder.py` | Setup C |
| `setups/common.py` | What the setups share: system prompts and how a task is shown |
| `run_all.py` | Loads the tasks and the model, runs the setups, grades the code and summarises each results folder |
| `report.py` | Analysis of a results folder: pass rates, paired tests, variance, failure causes, planning and context use |
| `make_pdf.py` | Builds `Jerald_AkhilTarun_432582_Report.pdf` from a results folder |
| `results/` | The results the report is based on |
| `Jerald_AkhilTarun_432582_Report.pdf` | The report |

## The experiment in `results/`

- Models: [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct),
  [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) and [gemma-3-1b-it](https://huggingface.co/google/gemma-3-1b-it).
- Tasks: the first 20 tasks of [MBPP+](https://huggingface.co/datasets/evalplus/mbppplus), graded with the full
  EvalPlus tests (20 s timeout per function).
- Each task is run 3 times per setup, with sampling at temperature 0.7 and top-p 0.95.
- Task sizes: k = 1, 2, 3 and 5 for the two Qwen models, and k = 1, 2 and 3 for Gemma.

A composite task of size k asks for k functions at once and only passes if all of them pass. The tasks are
dealt out in groups of k from seeded shuffles. A group is kept only if no two tasks use the same function name
and the k reference solutions, pasted into one module, pass all k tests. So every composite is solvable. The
groups are saved in `results/k<k>/composites.json`.

## Reproduce

The results folder must exist before a run. Nothing starts otherwise.

```bash
pip install torch transformers datasets matplotlib
hf auth login                                   # Gemma is a gated model
mkdir -p results
python run_all.py --selfcheck                   # no GPU: downloads MBPP+, checks tasks and composites
python run_all.py --models qwen-coder,qwen3,gemma --k 1,2,3 --runs 3 --results results
python run_all.py --models qwen-coder,qwen3 --k 5 --runs 3 --results results
python make_pdf.py results Jerald_AkhilTarun_432582_Report.pdf  # needs Google Chrome to print the PDF
```

Every finished attempt is written to `results/k<k>/<model>.jsonl` straight away. Running the same command
again skips what is already there, so a stopped run can be continued. `--stop-after MINUTES` ends a run
cleanly after that time. Run a single setup with `--setups A` (or B, C).

Other options: `--dataset humaneval` for HumanEval+, `--limit all` for the whole test split, `--backend vllm`
for faster batches, `--gpus N` to split a model over N GPUs, and bigger models such as `qwen-coder-7b`,
`qwen-coder-14b`, `qwen-coder-32b` or `qwen3-8b` (add `-think` for Qwen3's thinking mode). These were not
part of the final experiment.

## Output of a run

- `results/k<k>/summary.md`, `pass_rate.png`, `cost.png`: pass rate, variance, tokens, GPU time and McNemar
  tests between the setups, per task size.
- `results/scaling.md`, `scaling.png`: pass rate against k, next to what k = 1 predicts if the k functions
  were solved independently.
- Each line of `results/k<k>/<model>.jsonl` is one attempt: model, setup, task, run, pass or fail per
  function, the error, prompt and output tokens, GPU seconds, grading time, every model call's text and the
  extracted code.
