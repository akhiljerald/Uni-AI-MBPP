#!/bin/bash
# One SLURM job; every argument goes to run_all.py. Submit one job per model so they run in parallel:
#   sbatch job.sh --models qwen-coder-7b --k 1,2,3 --results results
#   sbatch job.sh --models qwen-coder-7b --dataset humaneval --limit all --results results-humaneval
#   sbatch --gres=gpu:v100:2 job.sh --models qwen-coder-14b --gpus 2 --k 1,2,3 --results results
# Smoke test first: sbatch job.sh --models qwen-coder --limit 2 --runs 1 --results results
# The results folder must exist (setup.sh creates results/ and results-humaneval/); jobs of different
# models can share it. A job that hits its time limit loses nothing: resubmit it to continue.
#SBATCH --job-name=agent-team-mbpp
#SBATCH --partition=informatik-mind
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module load nvidia/latest
export HF_HOME="$PWD/hf_cache" HF_HUB_OFFLINE=1

.venv/bin/python run_all.py "$@"
