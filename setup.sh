#!/bin/bash
# One-time setup on an Elwetritsch login node (compute nodes may have no internet).
# Creates the uv environment, downloads the given models plus MBPP+ and HumanEval+, and runs the self-check:
#   ./setup.sh qwen-coder,qwen3,qwen-coder-7b,qwen-coder-14b
# WITH_VLLM=1 ./setup.sh ... also installs vLLM. vLLM brings its own torch build, which may not support the
# V100 (compute capability 7.0); on V100 nodes keep the default transformers backend.
# Llama and Gemma are gated: accept their licenses on huggingface.co and run `.venv/bin/hf auth login` first.
# Safe to rerun.
set -euo pipefail
cd "$(dirname "$0")"
MODELS="${1:-qwen-coder,qwen3}"

mkdir -p logs results results-humaneval
[ -d .venv ] || uv venv --python 3.12 .venv
# cu126 wheels still contain kernels for the V100 (compute capability 7.0).
uv pip install --python .venv torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv "transformers>=4.56" accelerate datasets matplotlib numpy huggingface_hub
if [ "${WITH_VLLM:-0}" = 1 ]; then
    uv pip install --python .venv vllm
fi

export HF_HOME="$PWD/hf_cache"
.venv/bin/python run_all.py --download --models "$MODELS"
.venv/bin/python run_all.py --selfcheck --results results
.venv/bin/python run_all.py --selfcheck --dataset humaneval --results results-humaneval
