# Results (k3)

Pass rate is over all attempts (tasks × runs); ± is the standard deviation of the per-run pass rates.

| Model | Setup | Pass rate | Per-run rates | Tokens / attempt | Output tokens | GPU s / attempt |
|---|---|---|---|---|---|---|
| qwen-coder | A · single agent | 30.0% ± 5.0% | 30%, 25%, 35% | 454 | 117 | 0.75 |
| qwen-coder | B · plan, then code | 20.0% ± 0.0% | 20%, 20%, 20% | 929 | 578 | 3.02 |
| qwen-coder | C · planner + coder | 21.7% ± 2.9% | 20%, 20%, 25% | 2006 | 766 | 4.31 |
| qwen3 | A · single agent | 6.7% ± 2.9% | 5%, 5%, 10% | 496 | 155 | 1.35 |
| qwen3 | B · plan, then code | 8.3% ± 2.9% | 10%, 5%, 10% | 795 | 440 | 2.73 |
| qwen3 | C · planner + coder | 5.0% ± 5.0% | 5%, 0%, 10% | 1074 | 260 | 1.97 |
| gemma | A · single agent | 13.3% ± 2.9% | 10%, 15%, 15% | 789 | 440 | 3.20 |
| gemma | B · plan, then code | 6.7% ± 2.9% | 5%, 10%, 5% | 1410 | 1045 | 5.73 |
| gemma | C · planner + coder | 6.7% ± 7.6% | 5%, 0%, 15% | 1949 | 784 | 5.12 |

## Paired comparison (exact McNemar on matching task + run)

| Model | Comparison | Only first solved | Only second solved | p | Extra tokens per extra solve | Extra GPU s per extra solve |
|---|---|---|---|---|---|---|
| qwen-coder | C vs A | 3 | 8 | 0.227 | no extra solves | – |
| qwen-coder | C vs B | 5 | 4 | 1.000 | 64627 | 77.66 |
| qwen-coder | B vs A | 1 | 7 | 0.070 | no extra solves | – |
| qwen3 | C vs A | 0 | 1 | 1.000 | no extra solves | – |
| qwen3 | C vs B | 0 | 2 | 0.500 | no extra solves | – |
| qwen3 | B vs A | 2 | 1 | 1.000 | 17914 | 82.60 |
| gemma | C vs A | 3 | 7 | 0.344 | no extra solves | – |
| gemma | C vs B | 3 | 3 | 1.000 | no extra solves | – |
| gemma | B vs A | 3 | 7 | 0.344 | no extra solves | – |

## Tasks where the setups disagree (solved / runs)

**qwen-coder**

| Task | A | B | C |
|---|---|---|---|
| 18+19+64 | 3/3 | 2/3 | 3/3 |
| 57+58+59 | 0/3 | 0/3 | 1/3 |
| 57+62+66 | 1/3 | 0/3 | 0/3 |
| 58+11+65 | 0/3 | 0/3 | 1/3 |
| 59+64+66 | 2/3 | 3/3 | 3/3 |
| 62+61+12 | 2/3 | 0/3 | 1/3 |
| 63+68+12 | 1/3 | 0/3 | 0/3 |
| 64+18+66 | 3/3 | 2/3 | 3/3 |
| 64+68+18 | 3/3 | 3/3 | 1/3 |
| 66+62+56 | 3/3 | 2/3 | 0/3 |

**qwen3**

| Task | A | B | C |
|---|---|---|---|
| 18+19+64 | 1/3 | 3/3 | 1/3 |
| 64+18+66 | 3/3 | 2/3 | 2/3 |

**gemma**

| Task | A | B | C |
|---|---|---|---|
| 57+58+59 | 3/3 | 0/3 | 0/3 |
| 57+62+66 | 3/3 | 1/3 | 1/3 |
| 61+59+17 | 2/3 | 0/3 | 0/3 |
| 62+61+12 | 0/3 | 0/3 | 1/3 |
| 64+18+66 | 0/3 | 3/3 | 1/3 |
| 64+68+18 | 0/3 | 0/3 | 1/3 |
