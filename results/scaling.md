# Pass rate as tasks grow (composite tasks of k functions)

Observed: share of attempts where all k functions pass. Functions: share of single functions that pass.
Independent: what k=1 predicts if the k functions were solved independently (product of their k=1 solve rates).
Observed below Independent means combining tasks costs more than the sum of its parts.

| Model | Setup | k | Attempts | Observed | Functions | Independent |
|---|---|---|---|---|---|---|
| qwen-coder | A · single agent | 1 | 60 | 60.0% | 60.0% | – |
| qwen-coder | A · single agent | 2 | 60 | 31.7% | 59.2% | 33.3% |
| qwen-coder | A · single agent | 3 | 60 | 30.0% | 57.2% | 26.7% |
| qwen-coder | A · single agent | 5 | 60 | 1.7% | 53.3% | 2.8% |
| qwen-coder | B · plan, then code | 1 | 60 | 65.0% | 65.0% | – |
| qwen-coder | B · plan, then code | 2 | 60 | 35.0% | 59.2% | 37.8% |
| qwen-coder | B · plan, then code | 3 | 60 | 20.0% | 50.0% | 35.4% |
| qwen-coder | B · plan, then code | 5 | 60 | 3.3% | 51.3% | 8.1% |
| qwen-coder | C · planner + coder | 1 | 60 | 56.7% | 56.7% | – |
| qwen-coder | C · planner + coder | 2 | 60 | 18.3% | 49.2% | 35.6% |
| qwen-coder | C · planner + coder | 3 | 60 | 21.7% | 52.8% | 22.8% |
| qwen-coder | C · planner + coder | 5 | 60 | 3.3% | 54.0% | 1.8% |
| qwen3 | A · single agent | 1 | 60 | 50.0% | 50.0% | – |
| qwen3 | A · single agent | 2 | 60 | 15.0% | 36.7% | 23.3% |
| qwen3 | A · single agent | 3 | 60 | 6.7% | 30.0% | 15.0% |
| qwen3 | A · single agent | 5 | 60 | 0.0% | 34.7% | 0.0% |
| qwen3 | B · plan, then code | 1 | 60 | 45.0% | 45.0% | – |
| qwen3 | B · plan, then code | 2 | 60 | 16.7% | 40.8% | 17.2% |
| qwen3 | B · plan, then code | 3 | 60 | 8.3% | 35.6% | 10.6% |
| qwen3 | B · plan, then code | 5 | 60 | 0.0% | 37.3% | 0.0% |
| qwen3 | C · planner + coder | 1 | 60 | 48.3% | 48.3% | – |
| qwen3 | C · planner + coder | 2 | 60 | 18.3% | 34.2% | 18.9% |
| qwen3 | C · planner + coder | 3 | 60 | 5.0% | 31.1% | 13.9% |
| qwen3 | C · planner + coder | 5 | 60 | 0.0% | 35.7% | 0.0% |
| gemma | A · single agent | 1 | 60 | 63.3% | 63.3% | – |
| gemma | A · single agent | 2 | 60 | 26.7% | 55.0% | 40.0% |
| gemma | A · single agent | 3 | 60 | 13.3% | 45.0% | 39.4% |
| gemma | B · plan, then code | 1 | 60 | 41.7% | 41.7% | – |
| gemma | B · plan, then code | 2 | 60 | 11.7% | 43.3% | 14.4% |
| gemma | B · plan, then code | 3 | 60 | 6.7% | 36.7% | 3.3% |
| gemma | C · planner + coder | 1 | 60 | 53.3% | 53.3% | – |
| gemma | C · planner + coder | 2 | 60 | 18.3% | 50.8% | 25.6% |
| gemma | C · planner + coder | 3 | 60 | 6.7% | 38.9% | 15.9% |