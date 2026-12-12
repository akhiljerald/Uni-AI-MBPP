"""Colab only: runs the experiment one (k, model, setup) step at a time and downloads results.zip to this
computer after every step, so a lost session loses at most one step.

  %run colab_run.py                          # k = 1,2,3 for qwen-coder and qwen3
  %run colab_run.py 1,2,3,5 qwen-coder,qwen3 # choose k values and models

New session: upload the newest downloaded zip as results.zip next to this file, then %run again.
It unpacks it and run_all.py skips every attempt already in it.
"""

import shutil
import sys
from pathlib import Path

from google.colab import files
from IPython import get_ipython

ks = sys.argv[1] if len(sys.argv) > 1 else "1,2,3"
models = sys.argv[2] if len(sys.argv) > 2 else "qwen-coder,qwen3"

if Path("results.zip").exists() and not Path("results").exists():
    shutil.unpack_archive("results.zip", ".")
    print("restored results/ from results.zip")

shell = get_ipython()
shell.system("pip install -q datasets")
for k in ks.split(","):
    for model in models.split(","):
        for setup in "ABC":
            print(f"===== k={k} {model} {setup} =====", flush=True)
            shell.system(f"python run_all.py --k {k} --models {model} --setups {setup}")
            shutil.make_archive("results", "zip", ".", "results")
            files.download("results.zip")
