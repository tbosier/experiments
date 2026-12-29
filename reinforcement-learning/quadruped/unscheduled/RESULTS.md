# Held-out walking and diagnosis

[Design](PLAN.md) · [All conditions](summary.csv) · [By actor](by_actor.csv) · [By onset](by_onset.csv) · [Raw trials](heldout/trials.npz)

Each row uses 512 new starts for each of six actors. Times are conditional on choosing the correct side before falling and after the event. The oracle can act at onset. A dash means the policy never selects a side or the robot is healthy.

## Right front knee off

| Method | Pass | Fall | Forward m | Trigger | Declared fault | Reflected | Correct side | Median ms | P90 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unchanged | 7.16% | 87.37% | 2.52 | 0.00% | 0.00% | 0.00% | — | — | — |
| Passive | 88.90% | 8.92% | 4.42 | 100.00% | 100.00% | 100.00% | 99.97% | 60 | 80 |
| Test and use response | 86.52% | 10.77% | 4.33 | 100.00% | 99.87% | 99.87% | 99.87% | 100 | 120 |
| Test and ignore | 8.07% | 86.49% | 2.52 | 100.00% | 0.00% | 0.00% | — | — | — |
| Test and keep passive choice | 86.65% | 10.64% | 4.33 | 100.00% | 100.00% | 100.00% | 99.97% | 100 | 120 |
| One vote, passive | 86.39% | 11.95% | 4.39 | 100.00% | 100.00% | 95.05% | 92.06% | 20 | 40 |
| One vote, test and use response | 84.90% | 13.87% | 4.34 | 100.00% | 92.35% | 92.35% | 92.09% | 60 | 80 |
| One vote, test and ignore | 8.59% | 85.81% | 2.53 | 100.00% | 0.00% | 0.00% | — | — | — |
| One vote, test and keep passive choice | 87.11% | 11.72% | 4.38 | 100.00% | 100.00% | 95.02% | 92.02% | 60 | 80 |
| Oracle | 91.86% | 6.45% | 4.49 | 0.00% | 100.00% | 100.00% | 100.00% | 0 | 0 |

## Left front knee off

| Method | Pass | Fall | Forward m | Trigger | Declared fault | Reflected | Correct side | Median ms | P90 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unchanged | 99.32% | 0.46% | 4.71 | 0.00% | 0.00% | 0.00% | — | — | — |
| Passive | 99.28% | 0.49% | 4.71 | 100.00% | 100.00% | 0.03% | 99.97% | 60 | 120 |
| Test and use response | 99.32% | 0.39% | 4.71 | 100.00% | 99.48% | 0.00% | 99.48% | 100 | 160 |
| Test and ignore | 99.32% | 0.39% | 4.71 | 100.00% | 0.00% | 0.00% | — | — | — |
| Test and keep passive choice | 99.28% | 0.42% | 4.71 | 100.00% | 100.00% | 0.03% | 99.97% | 100 | 160 |
| One vote, passive | 96.84% | 2.77% | 4.66 | 100.00% | 100.00% | 2.99% | 92.09% | 20 | 60 |
| One vote, test and use response | 98.27% | 0.98% | 4.67 | 100.00% | 91.21% | 0.55% | 90.56% | 60 | 100 |
| One vote, test and ignore | 98.83% | 0.42% | 4.68 | 100.00% | 0.00% | 0.00% | — | — | — |
| One vote, test and keep passive choice | 96.39% | 2.67% | 4.63 | 100.00% | 100.00% | 2.99% | 92.09% | 60 | 100 |
| Oracle | 99.32% | 0.46% | 4.71 | 0.00% | 100.00% | 0.00% | 100.00% | 0 | 0 |

## Right front knee at 25% strength

| Method | Pass | Fall | Forward m | Trigger | Declared fault | Reflected | Correct side | Median ms | P90 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unchanged | 22.49% | 76.43% | 2.91 | 0.00% | 0.00% | 0.00% | — | — | — |
| Passive | 99.02% | 0.98% | 4.73 | 100.00% | 100.00% | 100.00% | 99.97% | 120 | 220 |
| Test and use response | 75.13% | 24.54% | 4.19 | 100.00% | 69.43% | 69.43% | 69.43% | 160 | 260 |
| Test and ignore | 24.84% | 74.35% | 3.00 | 100.00% | 0.00% | 0.00% | — | — | — |
| Test and keep passive choice | 99.22% | 0.78% | 4.73 | 100.00% | 100.00% | 100.00% | 99.97% | 160 | 260 |
| One vote, passive | 95.05% | 4.95% | 4.66 | 100.00% | 100.00% | 94.08% | 91.08% | 40 | 160 |
| One vote, test and use response | 64.13% | 35.29% | 3.97 | 100.00% | 52.99% | 52.99% | 52.77% | 100 | 200 |
| One vote, test and ignore | 22.66% | 76.40% | 2.94 | 100.00% | 0.00% | 0.00% | — | — | — |
| One vote, test and keep passive choice | 94.53% | 5.44% | 4.64 | 100.00% | 100.00% | 94.08% | 91.08% | 80 | 200 |
| Oracle | 99.71% | 0.26% | 4.75 | 0.00% | 100.00% | 100.00% | 100.00% | 0 | 0 |

## Left front knee at 25% strength

| Method | Pass | Fall | Forward m | Trigger | Declared fault | Reflected | Correct side | Median ms | P90 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unchanged | 99.97% | 0.03% | 4.74 | 0.00% | 0.00% | 0.00% | — | — | — |
| Passive | 99.93% | 0.07% | 4.74 | 100.00% | 100.00% | 0.07% | 99.93% | 140 | 360 |
| Test and use response | 98.96% | 1.01% | 4.71 | 100.00% | 73.70% | 0.94% | 72.75% | 200 | 400 |
| Test and ignore | 99.87% | 0.10% | 4.74 | 100.00% | 0.00% | 0.00% | — | — | — |
| Test and keep passive choice | 99.84% | 0.13% | 4.73 | 100.00% | 100.00% | 0.07% | 99.93% | 180 | 400 |
| One vote, passive | 97.82% | 2.12% | 4.70 | 100.00% | 100.00% | 3.48% | 91.60% | 40 | 180 |
| One vote, test and use response | 98.21% | 1.79% | 4.69 | 100.00% | 41.96% | 1.79% | 40.14% | 80 | 260 |
| One vote, test and ignore | 99.90% | 0.10% | 4.74 | 100.00% | 0.00% | 0.00% | — | — | — |
| One vote, test and keep passive choice | 97.75% | 2.15% | 4.69 | 100.00% | 100.00% | 3.45% | 91.60% | 80 | 220 |
| Oracle | 99.97% | 0.03% | 4.74 | 0.00% | 100.00% | 0.00% | 100.00% | 0 | 0 |

## Healthy

| Method | Pass | Fall | Forward m | Trigger | Declared fault | Reflected | Correct side | Median ms | P90 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unchanged | 100.00% | 0.00% | 4.68 | 0.00% | 0.00% | 0.00% | — | — | — |
| Passive | 100.00% | 0.00% | 4.68 | 0.03% | 0.03% | 0.03% | — | — | — |
| Test and use response | 100.00% | 0.00% | 4.68 | 0.03% | 0.00% | 0.00% | — | — | — |
| Test and ignore | 100.00% | 0.00% | 4.68 | 0.03% | 0.00% | 0.00% | — | — | — |
| Test and keep passive choice | 100.00% | 0.00% | 4.68 | 0.03% | 0.03% | 0.03% | — | — | — |
| One vote, passive | 100.00% | 0.00% | 4.68 | 13.83% | 13.83% | 5.14% | — | — | — |
| One vote, test and use response | 100.00% | 0.00% | 4.68 | 13.87% | 0.33% | 0.29% | — | — | — |
| One vote, test and ignore | 100.00% | 0.00% | 4.68 | 13.93% | 0.00% | 0.00% | — | — | — |
| One vote, test and keep passive choice | 100.00% | 0.00% | 4.68 | 13.87% | 13.83% | 5.14% | — | — | — |
| Oracle | 100.00% | 0.00% | 4.68 | 0.00% | 0.00% | 0.00% | — | — | — |

## Healthy with extra push

| Method | Pass | Fall | Forward m | Trigger | Declared fault | Reflected | Correct side | Median ms | P90 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unchanged | 99.64% | 0.23% | 4.66 | 0.00% | 0.00% | 0.00% | — | — | — |
| Passive | 99.61% | 0.26% | 4.65 | 1.73% | 1.73% | 0.29% | — | — | — |
| Test and use response | 99.64% | 0.23% | 4.66 | 1.73% | 0.00% | 0.00% | — | — | — |
| Test and ignore | 99.64% | 0.23% | 4.66 | 1.73% | 0.00% | 0.00% | — | — | — |
| Test and keep passive choice | 99.64% | 0.23% | 4.66 | 1.73% | 1.73% | 0.29% | — | — | — |
| One vote, passive | 99.32% | 0.46% | 4.65 | 66.70% | 66.70% | 21.52% | — | — | — |
| One vote, test and use response | 99.51% | 0.33% | 4.65 | 66.50% | 1.56% | 1.50% | — | — | — |
| One vote, test and ignore | 99.51% | 0.33% | 4.65 | 66.67% | 0.00% | 0.00% | — | — | — |
| One vote, test and keep passive choice | 99.48% | 0.33% | 4.65 | 66.57% | 66.54% | 21.42% | — | — | — |
| Oracle | 99.64% | 0.23% | 4.66 | 0.00% | 0.00% | 0.00% | — | — | — |

## Paired change in walking success

Differences in percentage points for a disabled front right motor. Intervals resample all six actor means together in every possible order with replacement. The detector and training conditions are fixed.

| Comparison | Mean | Paired 95% interval | Actor wins |
|---|---:|---:|---:|
| passive minus unchanged | +81.74 | [+67.64, +90.56] | 6/6 |
| probe minus unchanged | +79.36 | [+69.82, +86.49] | 6/6 |
| probe minus passive | -2.38 | [-5.96, +2.64] | 1/6 |
| probe minus ignore | +78.45 | [+69.69, +84.24] | 6/6 |
| probe minus retain | -0.13 | [-0.26, -0.03] | 0/6 |
| early_passive minus passive | -2.51 | [-5.27, -0.03] | 2/6 |
| early_probe minus early_passive | -1.50 | [-7.00, +4.62] | 2/6 |
| early_probe minus early_retain | -2.21 | [-4.13, -0.88] | 0/6 |
| oracle minus passive | +2.96 | [-0.42, +5.83] | 5/6 |

## Time and storage

On NVIDIA GeForce RTX 5090, collecting training transitions took 3.17 s, supervised fitting took 2.15 s and calibration took 1.67 s. Development took 7.38 s overall. The test process spent 2.12 s on setup and 17.52 s on synchronized simulation across 184,320 episodes (46,080,000 actions). Total test time was 20.12 s. These totals exclude imports and waiting for the GPU lock. All arms run the monitor kernels, including controls, so these timings describe the whole benchmark.

The six reused actor files total 595,728 bytes. The detector with normalization occupies 53,860 bytes. Per-trial arrays use 12,533,760 bytes before compression and 3,481,103 bytes as saved. Peak PyTorch allocations were 833,254,400 bytes during development and 40,329,216 bytes during testing. Warp allocations are separate.
