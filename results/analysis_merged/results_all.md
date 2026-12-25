# Results (all, 362 questions)

- full context: F1 0.728 [0.687, 0.768], EM 0.591, 3478 tokens
- oracle (2 gold paragraphs): F1 0.792 [0.757, 0.826], EM 0.641, 223 tokens

## F1 / EM / tokens per method and budget (F1 with 95% bootstrap interval)

| Method | Budget | F1 | 95% interval | EM | Avg tokens | Tokens vs full |
|---|---|---|---|---|---|
| Full context | 100% | 0.728 | [0.687, 0.768] | 0.591 | 3478 | 100% |
| relevance_only | 80% | 0.724 | [0.684, 0.764] | 0.599 | 2789 | 80% |
| cs:combo:0.6:mmr0.6 | 80% | 0.726 | [0.685, 0.766] | 0.588 | 2795 | 80% |
| learned:mlp:mmr0.6 | 80% | 0.727 | [0.687, 0.767] | 0.591 | 2796 | 80% |
| relevance_only | 60% | 0.718 | [0.677, 0.758] | 0.577 | 2102 | 60% |
| cs:combo:0.6:mmr0.6 | 60% | 0.721 | [0.680, 0.760] | 0.580 | 2118 | 61% |
| learned:mlp:mmr0.6 | 60% | 0.723 | [0.683, 0.763] | 0.580 | 2119 | 61% |
| relevance_only | 40% | 0.715 | [0.674, 0.756] | 0.575 | 1413 | 41% |
| cs:combo:0.6:mmr0.6 | 40% | 0.721 | [0.682, 0.760] | 0.575 | 1438 | 41% |
| learned:mlp:mmr0.6 | 40% | 0.737 | [0.697, 0.776] | 0.591 | 1436 | 41% |
| relevance_only | 20% | 0.685 | [0.642, 0.727] | 0.558 | 717 | 21% |
| cs:combo:0.6:mmr0.6 | 20% | 0.706 | [0.665, 0.746] | 0.555 | 742 | 21% |
| learned:mlp:mmr0.6 | 20% | 0.742 | [0.702, 0.782] | 0.608 | 736 | 21% |

## Paired differences in F1 (positive = first is better)

| Comparison | Budget | Mean difference | 95% interval | Interval excludes 0 |
|---|---|---|---|---|
| cs:combo:0.6:mmr0.6 vs relevance_only | 80% | +0.002 | [-0.020, +0.023] | no |
| learned:mlp:mmr0.6 vs relevance_only | 80% | +0.003 | [-0.018, +0.024] | no |
| cs:combo:0.6:mmr0.6 vs relevance_only | 60% | +0.003 | [-0.023, +0.028] | no |
| learned:mlp:mmr0.6 vs relevance_only | 60% | +0.005 | [-0.019, +0.030] | no |
| cs:combo:0.6:mmr0.6 vs relevance_only | 40% | +0.006 | [-0.024, +0.038] | no |
| learned:mlp:mmr0.6 vs relevance_only | 40% | +0.022 | [-0.009, +0.053] | no |
| cs:combo:0.6:mmr0.6 vs relevance_only | 20% | +0.021 | [-0.017, +0.059] | no |
| learned:mlp:mmr0.6 vs relevance_only | 20% | +0.057 | [+0.019, +0.096] | yes |
| relevance_only vs full context | 80% | -0.004 | [-0.022, +0.015] | no |
| cs:combo:0.6:mmr0.6 vs full context | 80% | -0.002 | [-0.019, +0.015] | no |
| learned:mlp:mmr0.6 vs full context | 80% | -0.001 | [-0.018, +0.017] | no |
| relevance_only vs full context | 60% | -0.010 | [-0.033, +0.012] | no |
| cs:combo:0.6:mmr0.6 vs full context | 60% | -0.007 | [-0.028, +0.014] | no |
| learned:mlp:mmr0.6 vs full context | 60% | -0.005 | [-0.027, +0.017] | no |
| relevance_only vs full context | 40% | -0.013 | [-0.042, +0.015] | no |
| cs:combo:0.6:mmr0.6 vs full context | 40% | -0.007 | [-0.029, +0.015] | no |
| learned:mlp:mmr0.6 vs full context | 40% | +0.009 | [-0.015, +0.033] | no |
| relevance_only vs full context | 20% | -0.043 | [-0.080, -0.007] | yes |
| cs:combo:0.6:mmr0.6 vs full context | 20% | -0.022 | [-0.053, +0.008] | no |
| learned:mlp:mmr0.6 vs full context | 20% | +0.014 | [-0.016, +0.044] | no |
| learned:mlp:mmr0.6 vs cs:combo:0.6:mmr0.6 | 80% | +0.001 | [-0.015, +0.018] | no |
| learned:mlp:mmr0.6 vs cs:combo:0.6:mmr0.6 | 60% | +0.003 | [-0.017, +0.022] | no |
| learned:mlp:mmr0.6 vs cs:combo:0.6:mmr0.6 | 40% | +0.016 | [-0.010, +0.042] | no |
| learned:mlp:mmr0.6 vs cs:combo:0.6:mmr0.6 | 20% | +0.036 | [+0.005, +0.069] | yes |

## F1 averaged over all tested budgets (one paired test per method instead of one per budget)

| Method | Mean F1 over budgets | 95% interval | vs relevance_only | vs full context |
|---|---|---|---|---|
| relevance_only | 0.711 | [0.674, 0.747] | - | -0.017 [-0.037, +0.002] |
| cs:combo:0.6:mmr0.6 | 0.718 | [0.682, 0.755] | +0.008 [-0.009, +0.026] | -0.010 [-0.026, +0.007] |
| learned:mlp:mmr0.6 | 0.732 | [0.696, 0.768] | +0.022 [+0.004, +0.040] * | +0.004 [-0.014, +0.022] |

(* = the 95% interval of the paired difference excludes 0)

## Smallest budget that keeps at least 95% of the full-context F1

- relevance_only: 40% budget, 1413 tokens (41% of full), F1 0.715
- cs:combo:0.6:mmr0.6: 20% budget, 742 tokens (21% of full), F1 0.706
- learned:mlp:mmr0.6: 20% budget, 736 tokens (21% of full), F1 0.742
