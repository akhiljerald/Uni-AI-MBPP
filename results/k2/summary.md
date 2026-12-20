# Results (k2)

Pass rate is over all attempts (tasks × runs); ± is the standard deviation of the per-run pass rates.

| Model | Setup | Pass rate | Per-run rates | Tokens / attempt | Output tokens | GPU s / attempt |
|---|---|---|---|---|---|---|
| qwen-coder | A · single agent | 31.7% ± 5.8% | 25%, 35%, 35% | 333 | 94 | 0.87 |
| qwen-coder | B · plan, then code | 35.0% ± 5.0% | 35%, 30%, 40% | 756 | 502 | 2.59 |
| qwen-coder | C · planner + coder | 18.3% ± 2.9% | 15%, 20%, 20% | 1516 | 586 | 3.13 |
| qwen3 | A · single agent | 15.0% ± 5.0% | 10%, 15%, 20% | 344 | 100 | 0.96 |
| qwen3 | B · plan, then code | 16.7% ± 5.8% | 20%, 20%, 10% | 570 | 312 | 2.18 |
| qwen3 | C · planner + coder | 18.3% ± 7.6% | 25%, 20%, 10% | 866 | 260 | 2.57 |
| gemma | A · single agent | 26.7% ± 2.9% | 30%, 25%, 25% | 498 | 251 | 1.95 |
| gemma | B · plan, then code | 11.7% ± 2.9% | 15%, 10%, 10% | 1118 | 855 | 4.54 |
| gemma | C · planner + coder | 18.3% ± 10.4% | 10%, 15%, 30% | 1522 | 618 | 4.71 |

## Paired comparison (exact McNemar on matching task + run)

| Model | Comparison | Only first solved | Only second solved | p | Extra tokens per extra solve | Extra GPU s per extra solve |
|---|---|---|---|---|---|---|
| qwen-coder | C vs A | 3 | 11 | 0.057 | no extra solves | – |
| qwen-coder | C vs B | 4 | 14 | 0.031 | no extra solves | – |
| qwen-coder | B vs A | 10 | 8 | 0.815 | 12669 | 51.70 |
| qwen3 | C vs A | 4 | 2 | 0.688 | 15650 | 48.44 |
| qwen3 | C vs B | 3 | 2 | 1.000 | 17748 | 23.48 |
| qwen3 | B vs A | 4 | 3 | 1.000 | 13553 | 73.40 |
| gemma | C vs A | 7 | 12 | 0.359 | no extra solves | – |
| gemma | C vs B | 10 | 6 | 0.454 | 6060 | 2.62 |
| gemma | B vs A | 1 | 10 | 0.012 | no extra solves | – |

## Tasks where the setups disagree (solved / runs)

**qwen-coder**

| Task | A | B | C |
|---|---|---|---|
| 11+68 | 0/3 | 2/3 | 0/3 |
| 12+62 | 3/3 | 1/3 | 0/3 |
| 14+58 | 1/3 | 3/3 | 0/3 |
| 16+19 | 0/3 | 1/3 | 0/3 |
| 19+56 | 3/3 | 1/3 | 0/3 |
| 56+63 | 2/3 | 1/3 | 0/3 |
| 59+18 | 0/3 | 1/3 | 2/3 |
| 63+67 | 0/3 | 1/3 | 0/3 |
| 64+57 | 2/3 | 2/3 | 3/3 |
| 65+17 | 3/3 | 1/3 | 2/3 |
| 65+18 | 2/3 | 3/3 | 1/3 |
| 68+14 | 0/3 | 1/3 | 0/3 |

**qwen3**

| Task | A | B | C |
|---|---|---|---|
| 14+58 | 0/3 | 2/3 | 2/3 |
| 19+56 | 1/3 | 0/3 | 2/3 |
| 56+63 | 1/3 | 0/3 | 0/3 |
| 65+17 | 1/3 | 0/3 | 1/3 |
| 65+18 | 0/3 | 2/3 | 0/3 |

**gemma**

| Task | A | B | C |
|---|---|---|---|
| 12+62 | 3/3 | 1/3 | 1/3 |
| 14+58 | 1/3 | 0/3 | 1/3 |
| 59+18 | 2/3 | 1/3 | 0/3 |
| 59+61 | 2/3 | 1/3 | 0/3 |
| 61+12 | 1/3 | 0/3 | 1/3 |
| 63+67 | 0/3 | 0/3 | 1/3 |
| 64+17 | 0/3 | 0/3 | 2/3 |
| 64+57 | 1/3 | 0/3 | 1/3 |
| 65+17 | 3/3 | 2/3 | 1/3 |
| 65+18 | 3/3 | 1/3 | 2/3 |
| 67+58 | 0/3 | 1/3 | 0/3 |
| 68+14 | 0/3 | 0/3 | 1/3 |
