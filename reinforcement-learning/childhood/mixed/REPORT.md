# One policy for all ten towns

[Design and interpretation](README.md) · [Per-seed measurements](scores.csv) · [Training code](../../src/child_mixed.py) · [Earlier sequential study](../REPORT.md)

Each method gets 19,200 training actions, including any preparation. Each run ends with one network. We tested that network on the same 512 held-out trips in each town. Values average 24 paired runs on an NVIDIA GeForce RTX 5090. Lower times and higher success rates are better.

| Method | Weight bytes | PPO updates | Offline steps | Prep s | Towns s | Sleep s | Total s | Success | Weakest town |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint, width 64 | 30,224 | 27 | 0 | 0.000 | 0.344 | 0.000 | 0.344 | 98.55% | 96.75% |
| Joint, width 249 | 301,804 | 27 | 0 | 0.000 | 0.350 | 0.000 | 0.350 | 96.40% | 88.99% |
| Childhood → joint | 30,224 | 36 | 0 | 0.227 | 0.245 | 0.000 | 0.472 | 98.89% | 97.61% |
| Childhood → one town at a time | 30,224 | 36 | 0 | 0.227 | 0.267 | 0.000 | 0.494 | 79.92% | 23.62% |
| Childhood → one town at a time + sleep | 30,224 | 36 | 160 | 0.227 | 0.248 | 0.274 | 0.749 | 95.06% | 76.81% |

Weakest town is the mean of the minimum of each run’s ten success rates. PPO updates include lessons. Each PPO update does three optimizer steps. The joint runs can revisit all towns throughout training. The sequential runs lose direct access to previous towns.

## Does more joint training help?

The first checkpoint uses the same 1,920 town trips as the prepared agents. The second spends the same total number of actions. The last extends training. All ten means the fraction of seeds reaching at least 80% on every town at the same checkpoint.

| Method | PPO updates | Mean actions | Train s | Success | Weakest town | All ten |
|---|---:|---:|---:|---:|---:|---:|
| Joint, width 64 | 20 | 14,592 | 0.255 | 97.92% | 95.72% | 100.0% |
| Joint, width 64 | 27 | 19,200 | 0.344 | 98.55% | 96.75% | 100.0% |
| Joint, width 64 | 64 | 46,195 | 0.813 | 99.77% | 99.46% | 100.0% |
| Joint, width 249 | 20 | 14,592 | 0.262 | 96.00% | 88.93% | 83.3% |
| Joint, width 249 | 27 | 19,200 | 0.350 | 96.40% | 88.99% | 87.5% |
| Joint, width 249 | 64 | 46,195 | 0.826 | 97.33% | 94.91% | 95.8% |

## Paired comparisons at equal actions

The table subtracts the small joint model’s score from each alternative. A positive value favors the alternative. The intervals resample whole paired seeds 10,000 times.

| Alternative | Success change in percentage points, 95% interval |
|---|---:|
| Joint, width 249 | -2.15 [-4.19, -0.56] |
| Childhood → joint | +0.33 [-0.46, +1.12] |
| Childhood → one town at a time | -18.63 [-22.61, -14.78] |
| Childhood → one town at a time + sleep | -3.49 [-6.75, -0.75] |

## How fast can one joint policy pass every town?

On 24 new seeds we checked 256 validation trips per town after each town update. Training stopped the first time all ten towns reached 80% in the same check, or at 19,200 training actions. Then we tested the chosen weights once on 512 separate trips per town. All means include any runs reaching the limit. [Per-seed costs and scores](stop/scores.csv)

| Method | Passed validation | Prep updates | Town updates | Training actions | Train s | Check actions | Check s | Train + check s | Test success | Passed all ten on test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint, width 64 | 24/24 | 0 | 15.58 | 11,363 | 0.202 | 303,189 | 0.044 | 0.247 | 96.47% | 24/24 |
| Joint, width 249 | 24/24 | 0 | 8.21 | 5,989 | 0.104 | 159,701 | 0.023 | 0.126 | 94.16% | 24/24 |
| Childhood → joint | 24/24 | 16 | 5.42 | 8,560 | 0.292 | 105,387 | 0.015 | 0.307 | 97.49% | 24/24 |
