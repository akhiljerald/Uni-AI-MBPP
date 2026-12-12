# Results

Pass rate is over all attempts (20 tasks × runs); ± is the standard deviation of the per-run pass rates.

| Model | Setup | Pass rate | Per-run rates | Tokens / attempt | Output tokens | GPU s / attempt |
|---|---|---|---|---|---|---|
| qwen-coder | A · single agent | 68.3% ± 2.9% | 70%, 70%, 65% | 172 | 45 | 2.21 |
| qwen-coder | B · plan, then code | 65.0% ± 5.0% | 60%, 65%, 70% | 486 | 348 | 16.00 |
| qwen-coder | C · planner + coder | 61.7% ± 5.8% | 65%, 55%, 65% | 796 | 298 | 14.16 |
| qwen3 | A · single agent | 58.3% ± 2.9% | 55%, 60%, 60% | 165 | 34 | 1.92 |
| qwen3 | B · plan, then code | 53.3% ± 5.8% | 50%, 60%, 50% | 322 | 180 | 9.92 |
| qwen3 | C · planner + coder | 55.0% ± 8.7% | 65%, 50%, 50% | 488 | 126 | 6.93 |

## Paired comparison (exact McNemar on matching task + run)

| Model | Comparison | Only first solved | Only second solved | p | Extra tokens per extra solve | Extra GPU s per extra solve |
|---|---|---|---|---|---|---|
| qwen-coder | C vs A | 6 | 10 | 0.454 | no extra solves | – |
| qwen-coder | C vs B | 7 | 9 | 0.804 | no extra solves | – |
| qwen-coder | B vs A | 6 | 8 | 0.791 | no extra solves | – |
| qwen3 | C vs A | 7 | 9 | 0.804 | no extra solves | – |
| qwen3 | C vs B | 7 | 6 | 1.000 | 9952 | -179.95 |
| qwen3 | B vs A | 4 | 7 | 0.549 | no extra solves | – |

## Tasks where the setups disagree (solved / runs)

**qwen-coder**

| Task | A | B | C |
|---|---|---|---|
| 11 | 3/3 | 2/3 | 1/3 |
| 12 | 3/3 | 1/3 | 2/3 |
| 16 | 3/3 | 1/3 | 2/3 |
| 18 | 3/3 | 3/3 | 2/3 |
| 20 | 0/3 | 1/3 | 0/3 |
| 56 | 2/3 | 3/3 | 2/3 |
| 57 | 2/3 | 3/3 | 3/3 |
| 58 | 2/3 | 3/3 | 2/3 |
| 59 | 0/3 | 1/3 | 1/3 |
| 61 | 1/3 | 2/3 | 1/3 |
| 65 | 3/3 | 2/3 | 2/3 |
| 68 | 3/3 | 1/3 | 3/3 |

**qwen3**

| Task | A | B | C |
|---|---|---|---|
| 11 | 2/3 | 1/3 | 0/3 |
| 12 | 3/3 | 3/3 | 2/3 |
| 14 | 1/3 | 2/3 | 1/3 |
| 16 | 3/3 | 3/3 | 1/3 |
| 19 | 3/3 | 2/3 | 3/3 |
| 20 | 1/3 | 0/3 | 1/3 |
| 56 | 1/3 | 2/3 | 2/3 |
| 61 | 0/3 | 1/3 | 2/3 |
| 65 | 3/3 | 0/3 | 2/3 |
| 67 | 0/3 | 0/3 | 1/3 |
