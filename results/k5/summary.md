# Results (k5)

Pass rate is over all attempts (tasks × runs); ± is the standard deviation of the per-run pass rates.

| Model | Setup | Pass rate | Per-run rates | Tokens / attempt | Output tokens | GPU s / attempt |
|---|---|---|---|---|---|---|
| qwen-coder | A · single agent | 1.7% ± 2.9% | 0%, 5%, 0% | 696 | 176 | 0.92 |
| qwen-coder | B · plan, then code | 3.3% ± 2.9% | 0%, 5%, 5% | 1272 | 738 | 4.08 |
| qwen-coder | C · planner + coder | 3.3% ± 5.8% | 10%, 0%, 0% | 2775 | 996 | 5.80 |
| qwen3 | A · single agent | 0.0% ± 0.0% | 0%, 0%, 0% | 753 | 229 | 1.68 |
| qwen3 | B · plan, then code | 0.0% ± 0.0% | 0%, 0%, 0% | 1090 | 553 | 3.63 |
| qwen3 | C · planner + coder | 0.0% ± 0.0% | 0%, 0%, 0% | 1611 | 418 | 5.76 |

## Paired comparison (exact McNemar on matching task + run)

| Model | Comparison | Only first solved | Only second solved | p | Extra tokens per extra solve | Extra GPU s per extra solve |
|---|---|---|---|---|---|---|
| qwen-coder | C vs A | 2 | 1 | 1.000 | 124722 | 292.89 |
| qwen-coder | C vs B | 2 | 2 | 1.000 | no extra solves | – |
| qwen-coder | B vs A | 2 | 1 | 1.000 | 34521 | 189.80 |
| qwen3 | C vs A | 0 | 0 | 1.000 | no extra solves | – |
| qwen3 | C vs B | 0 | 0 | 1.000 | no extra solves | – |
| qwen3 | B vs A | 0 | 0 | 1.000 | no extra solves | – |

## Tasks where the setups disagree (solved / runs)

**qwen-coder**

| Task | A | B | C |
|---|---|---|---|
| 16+19+17+68+66 | 0/3 | 1/3 | 0/3 |
| 57+58+66+62+11 | 0/3 | 0/3 | 1/3 |
| 57+62+59+14+19 | 0/3 | 1/3 | 0/3 |
| 61+18+17+56+68 | 0/3 | 0/3 | 1/3 |
| 66+63+57+18+56 | 1/3 | 0/3 | 0/3 |

**qwen3**

| Task | A | B | C |
|---|---|---|---|
