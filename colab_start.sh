#!/bin/bash
# Starts the full run on a Colab VM in the background and returns at once.
# Gated models (llama, gemma) fail fast without `hf auth login` and are skipped.
#   colab ssh -- bash /content/agent-team-mbpp/colab_start.sh
cd /content/agent-team-mbpp
nohup bash -c 'for m in qwen-coder qwen3 llama gemma; do python experiment.py --model "$m"; done; python analyze.py' \
    > run.log 2>&1 < /dev/null &
echo "started pid $!"
