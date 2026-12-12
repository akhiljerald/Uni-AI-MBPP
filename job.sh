#!/bin/bash
# One array task per model, each on its own V100: sbatch job.sh            (k=1)
#                                                 sbatch job.sh --k 3      (composites of 3)
# Smoke test first: sbatch --array=0 job.sh --limit 2 --runs 1
#SBATCH --job-name=agent-team-mbpp
#SBATCH --partition=informatik-mind
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module load nvidia/latest
export HF_HOME="$PWD/hf_cache" HF_HUB_OFFLINE=1

MODELS=(qwen-coder qwen3 llama gemma)
.venv/bin/python run_all.py --models "${MODELS[$SLURM_ARRAY_TASK_ID]}" "$@"
