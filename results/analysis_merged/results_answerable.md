# Results (answerable, 305 questions)

- full context: F1 0.823 [0.788, 0.858], EM 0.675, 3493 tokens
- oracle (2 gold paragraphs): F1 0.925 [0.908, 0.941], EM 0.761, 224 tokens

## F1 / EM / tokens per method and budget (F1 with 95% bootstrap interval)

| Method | Budget | F1 | 95% interval | EM | Avg tokens | Tokens vs full |
|---|---|---|---|---|---|
| Full context | 100% | 0.823 | [0.788, 0.858] | 0.675 | 3493 | 100% |
| relevance_only | 80% | 0.824 | [0.789, 0.859] | 0.692 | 2801 | 80% |
| cs:combo:0.6:mmr0.6 | 80% | 0.822 | [0.785, 0.856] | 0.675 | 2807 | 80% |
| learned:mlp:mmr0.6 | 80% | 0.825 | [0.790, 0.859] | 0.675 | 2807 | 80% |
| relevance_only | 60% | 0.819 | [0.783, 0.854] | 0.669 | 2110 | 60% |
| cs:combo:0.6:mmr0.6 | 60% | 0.823 | [0.788, 0.857] | 0.669 | 2127 | 61% |
| learned:mlp:mmr0.6 | 60% | 0.824 | [0.790, 0.858] | 0.669 | 2128 | 61% |
| relevance_only | 40% | 0.816 | [0.780, 0.851] | 0.659 | 1418 | 41% |
| cs:combo:0.6:mmr0.6 | 40% | 0.821 | [0.786, 0.855] | 0.659 | 1444 | 41% |
| learned:mlp:mmr0.6 | 40% | 0.827 | [0.791, 0.859] | 0.666 | 1443 | 41% |
| relevance_only | 20% | 0.776 | [0.736, 0.817] | 0.636 | 720 | 21% |
| cs:combo:0.6:mmr0.6 | 20% | 0.803 | [0.765, 0.838] | 0.636 | 745 | 21% |
| learned:mlp:mmr0.6 | 20% | 0.846 | [0.813, 0.878] | 0.698 | 739 | 21% |

## Paired differences in F1 (positive = first is better)

| Comparison | Budget | Mean difference | 95% interval | Interval excludes 0 |
|---|---|---|---|---|
| cs:combo:0.6:mmr0.6 vs relevance_only | 80% | -0.003 | [-0.026, +0.020] | no |
| learned:mlp:mmr0.6 vs relevance_only | 80% | +0.000 | [-0.022, +0.023] | no |
| cs:combo:0.6:mmr0.6 vs relevance_only | 60% | +0.004 | [-0.025, +0.033] | no |
| learned:mlp:mmr0.6 vs relevance_only | 60% | +0.005 | [-0.021, +0.032] | no |
| cs:combo:0.6:mmr0.6 vs relevance_only | 40% | +0.004 | [-0.032, +0.040] | no |
| learned:mlp:mmr0.6 vs relevance_only | 40% | +0.010 | [-0.023, +0.044] | no |
| cs:combo:0.6:mmr0.6 vs relevance_only | 20% | +0.026 | [-0.015, +0.068] | no |
| learned:mlp:mmr0.6 vs relevance_only | 20% | +0.070 | [+0.029, +0.110] | yes |
| relevance_only vs full context | 80% | +0.002 | [-0.019, +0.022] | no |
| cs:combo:0.6:mmr0.6 vs full context | 80% | -0.001 | [-0.020, +0.018] | no |
| learned:mlp:mmr0.6 vs full context | 80% | +0.002 | [-0.016, +0.020] | no |
| relevance_only vs full context | 60% | -0.004 | [-0.028, +0.020] | no |
| cs:combo:0.6:mmr0.6 vs full context | 60% | +0.000 | [-0.023, +0.024] | no |
| learned:mlp:mmr0.6 vs full context | 60% | +0.001 | [-0.021, +0.024] | no |
| relevance_only vs full context | 40% | -0.006 | [-0.039, +0.025] | no |
| cs:combo:0.6:mmr0.6 vs full context | 40% | -0.002 | [-0.023, +0.019] | no |
| learned:mlp:mmr0.6 vs full context | 40% | +0.004 | [-0.021, +0.029] | no |
| relevance_only vs full context | 20% | -0.047 | [-0.086, -0.006] | yes |
| cs:combo:0.6:mmr0.6 vs full context | 20% | -0.020 | [-0.054, +0.013] | no |
| learned:mlp:mmr0.6 vs full context | 20% | +0.023 | [-0.008, +0.054] | no |
| learned:mlp:mmr0.6 vs cs:combo:0.6:mmr0.6 | 80% | +0.003 | [-0.014, +0.020] | no |
| learned:mlp:mmr0.6 vs cs:combo:0.6:mmr0.6 | 60% | +0.001 | [-0.020, +0.023] | no |
| learned:mlp:mmr0.6 vs cs:combo:0.6:mmr0.6 | 40% | +0.006 | [-0.020, +0.032] | no |
| learned:mlp:mmr0.6 vs cs:combo:0.6:mmr0.6 | 20% | +0.043 | [+0.008, +0.080] | yes |

## F1 averaged over all tested budgets (one paired test per method instead of one per budget)

| Method | Mean F1 over budgets | 95% interval | vs relevance_only | vs full context |
|---|---|---|---|---|
| relevance_only | 0.809 | [0.778, 0.839] | - | -0.014 [-0.036, +0.008] |
| cs:combo:0.6:mmr0.6 | 0.817 | [0.787, 0.847] | +0.008 [-0.012, +0.028] | -0.006 [-0.022, +0.011] |
| learned:mlp:mmr0.6 | 0.830 | [0.800, 0.860] | +0.021 [+0.001, +0.042] * | +0.007 [-0.011, +0.027] |

(* = the 95% interval of the paired difference excludes 0)

## Smallest budget that keeps at least 95% of the full-context F1

- relevance_only: 40% budget, 1418 tokens (41% of full), F1 0.816
- cs:combo:0.6:mmr0.6: 20% budget, 745 tokens (21% of full), F1 0.803
- learned:mlp:mmr0.6: 20% budget, 739 tokens (21% of full), F1 0.846
