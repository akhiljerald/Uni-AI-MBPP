# Results (k1)

Pass rate is over all attempts (tasks × runs); ± is the standard deviation of the per-run pass rates.

| Model | Setup | Pass rate | Per-run rates | Tokens / attempt | Output tokens | GPU s / attempt |
|---|---|---|---|---|---|---|
| qwen-coder | A · single agent | 60.0% ± 8.7% | 70%, 55%, 55% | 174 | 48 | 0.40 |
| qwen-coder | B · plan, then code | 65.0% ± 5.0% | 70%, 60%, 65% | 499 | 361 | 2.13 |
| qwen-coder | C · planner + coder | 56.7% ± 10.4% | 60%, 45%, 65% | 794 | 297 | 1.75 |
| qwen3 | A · single agent | 50.0% ± 5.0% | 55%, 45%, 50% | 168 | 38 | 0.26 |
| qwen3 | B · plan, then code | 45.0% ± 0.0% | 45%, 45%, 45% | 328 | 186 | 1.21 |
| qwen3 | C · planner + coder | 48.3% ± 5.8% | 55%, 45%, 45% | 484 | 127 | 0.96 |
| gemma | A · single agent | 63.3% ± 7.6% | 55%, 70%, 65% | 247 | 119 | 0.86 |
| gemma | B · plan, then code | 41.7% ± 2.9% | 40%, 45%, 40% | 485 | 344 | 2.17 |
| gemma | C · planner + coder | 53.3% ± 5.8% | 60%, 50%, 50% | 845 | 343 | 2.40 |

## Paired comparison (exact McNemar on matching task + run)

| Model | Comparison | Only first solved | Only second solved | p | Extra tokens per extra solve | Extra GPU s per extra solve |
|---|---|---|---|---|---|---|
| qwen-coder | C vs A | 7 | 9 | 0.804 | no extra solves | – |
| qwen-coder | C vs B | 6 | 11 | 0.332 | no extra solves | – |
| qwen-coder | B vs A | 7 | 4 | 0.549 | 6508 | 34.72 |
| qwen3 | C vs A | 2 | 3 | 1.000 | no extra solves | – |
| qwen3 | C vs B | 6 | 4 | 0.754 | 4662 | -7.32 |
| qwen3 | B vs A | 4 | 7 | 0.549 | no extra solves | – |
| gemma | C vs A | 5 | 11 | 0.210 | no extra solves | – |
| gemma | C vs B | 12 | 5 | 0.143 | 3086 | 2.02 |
| gemma | B vs A | 3 | 16 | 0.004 | no extra solves | – |

## Tasks where the setups disagree (solved / runs)

**qwen-coder**

| Task | A | B | C |
|---|---|---|---|
| 11 | 0/3 | 0/3 | 1/3 |
| 12 | 3/3 | 2/3 | 2/3 |
| 14 | 1/3 | 2/3 | 1/3 |
| 19 | 3/3 | 3/3 | 2/3 |
| 20 | 0/3 | 0/3 | 1/3 |
| 56 | 1/3 | 2/3 | 2/3 |
| 57 | 3/3 | 3/3 | 2/3 |
| 58 | 2/3 | 3/3 | 2/3 |
| 59 | 1/3 | 2/3 | 2/3 |
| 61 | 1/3 | 2/3 | 2/3 |
| 62 | 3/3 | 3/3 | 2/3 |
| 63 | 0/3 | 1/3 | 0/3 |
| 65 | 3/3 | 2/3 | 3/3 |
| 68 | 3/3 | 2/3 | 0/3 |

**qwen3**

| Task | A | B | C |
|---|---|---|---|
| 12 | 3/3 | 2/3 | 2/3 |
| 14 | 1/3 | 3/3 | 2/3 |
| 17 | 3/3 | 2/3 | 3/3 |
| 18 | 3/3 | 2/3 | 3/3 |
| 19 | 3/3 | 2/3 | 3/3 |
| 56 | 2/3 | 3/3 | 1/3 |
| 61 | 1/3 | 0/3 | 2/3 |
| 65 | 2/3 | 1/3 | 1/3 |

**gemma**

| Task | A | B | C |
|---|---|---|---|
| 12 | 2/3 | 1/3 | 0/3 |
| 14 | 0/3 | 2/3 | 2/3 |
| 16 | 0/3 | 0/3 | 1/3 |
| 18 | 3/3 | 2/3 | 3/3 |
| 56 | 0/3 | 0/3 | 1/3 |
| 57 | 3/3 | 0/3 | 2/3 |
| 58 | 3/3 | 2/3 | 2/3 |
| 59 | 2/3 | 0/3 | 1/3 |
| 64 | 3/3 | 0/3 | 2/3 |
| 65 | 3/3 | 2/3 | 3/3 |
| 67 | 3/3 | 0/3 | 0/3 |
| 68 | 3/3 | 3/3 | 2/3 |
