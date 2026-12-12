#!/bin/bash
# One-time setup on an Elwetritsch login node (compute nodes may have no internet).
# Creates the uv environment, downloads the four models into ./hf_cache and MBPP+ into mbppplus.json.
# Llama and Gemma are gated: accept their licenses on huggingface.co and run
# `.venv/bin/hf auth login`, then rerun this script (it is safe to rerun).
set -euo pipefail
cd "$(dirname "$0")"

mkdir -p logs results
[ -d .venv ] || uv venv --python 3.12 .venv
# cu126 wheels still contain kernels for the V100 (compute capability 7.0).
uv pip install --python .venv torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv "transformers>=4.56" accelerate datasets matplotlib

export HF_HOME="$PWD/hf_cache"
for model in Qwen/Qwen2.5-Coder-1.5B-Instruct Qwen/Qwen3-0.6B meta-llama/Llama-3.2-1B-Instruct google/gemma-3-1b-it; do
    .venv/bin/hf download "$model" --exclude "*.gguf" "original/*" || echo "SKIPPED $model (gated: accept license + hf auth login)"
done

.venv/bin/python run_all.py --selfcheck   # also downloads MBPP+ into mbppplus.json
