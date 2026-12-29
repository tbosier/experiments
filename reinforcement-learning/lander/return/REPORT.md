# First lessons, forgetting and the return to LunarLander

[Design and interpretation](README.md) · [Per-seed measurements](scores.csv) · [Saved tensors](checkpoints.csv)

![Initial training costs and retention of both tasks](comparison.svg)

Each row averages 6 paired seeds. Each check uses two separate sets of 16 greedy starts. A policy passes if both mean returns reach 200 at one checkpoint. We skip the second set if the first fails. The test set of 50 fresh starts never picks a checkpoint. Landing means the simulator gave its positive terminal outcome.

## First encounter

New actions are LunarLander actions until the first pass, capped at 491,520. All actions include the lessons. PPO s measures new training, including physics. Checks s adds the time spent evaluating the stopping criterion only. Initial and final rates come from the test set.

| Start | Passes | Lessons | New actions | All actions | New PPO updates | PPO s | Checks s | Initial landing | Final landing | Final return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch PPO | 5/6 | 0 | 278,528 | 278,528 | 68.00 | 28.18 | 3.95 | 0.00% | 94.67% | 230.3 |
| Steering only | 6/6 | 49,152 | 114,688 | 163,840 | 28.00 | 11.11 | 2.24 | 0.00% | 99.33% | 231.9 |
| Throttle only | 6/6 | 49,152 | 174,763 | 223,915 | 42.67 | 17.58 | 2.47 | 4.33% | 81.67% | 214.0 |
| Both lessons | 6/6 | 98,304 | 5,461 | 103,765 | 1.33 | 0.59 | 0.56 | 90.33% | 93.33% | 244.2 |

### Actions on individual seeds

Each number counts additional LunarLander actions. An asterisk indicates a miss at the cap.

| Seed | Scratch | Steering | Throttle | Both | Flight only | Rehearsed both | Separate pilots |
|---|---:|---:|---:|---:|---:|---:|---:|
| 41 | 196,608 | 327,680 | 360,448 | 32,768 | 491,520∗ | 0 | 0 |
| 42 | 491,520∗ | 65,536 | 229,376 | 0 | 491,520∗ | 0 | 0 |
| 43 | 327,680 | 65,536 | 131,072 | 0 | 491,520∗ | 0 | 0 |
| 44 | 196,608 | 65,536 | 98,304 | 0 | 491,520∗ | 0 | 0 |
| 45 | 262,144 | 98,304 | 98,304 | 0 | 491,520∗ | 0 | 0 |
| 46 | 196,608 | 65,536 | 131,072 | 0 | 491,520∗ | 0 | 0 |

### What did pretraining save?

Each comparison subtracts the prepared arm from scratch. Positive means a saving. Intervals resample paired seeds 10,000 times. Misses count at the limit. The added lesson actions are included in the middle column. Saved seconds cover the new PPO work only.

| Start | New actions saved | All actions saved, 95% interval | New PPO seconds saved, 95% interval |
|---|---:|---:|---:|
| Steering only | +163,840 | +114,688 [-27,307, +251,221] | +17.07 [+1.56, +31.39] |
| Throttle only | +103,765 | +54,613 [-65,536, +152,917] | +10.61 [-2.52, +21.47] |
| Both lessons | +273,067 | +174,763 [+98,304, +273,067] | +27.59 [+19.20, +38.37] |

### Retention of the original controls

We tested each policy on 1,024 previously unused starts per isolated drill with its original input mask, permitted actions and reward. Higher is better within a drill. These scores are returns in different units. A decrease can reflect adaptation to the coupled physics of the full game.

| Start | Steering before | Steering after | Throttle before | Throttle after |
|---|---:|---:|---:|---:|
| Scratch PPO | -115.081 | -4.439 | -39.870 | -7.436 |
| Steering only | -0.410 | -0.960 | -43.117 | -7.681 |
| Throttle only | -84.367 | -4.756 | 0.406 | 0.397 |
| Both lessons | -0.409 | -1.005 | 0.406 | 0.395 |

## Returning after the second task

Here each pilot has already learned LunarLander and then encountered Drift Relay. The separate option keeps a dedicated lander and a tiny independent flight model. Flight only and Rehearsed both share a network between tasks. We charge zero new training if the saved policy passes immediately. A capped failure is an incomplete recovery.

| Start | Weight bytes | Passes | Passed at zero | New actions | New PPO updates | PPO s | Checks s | Landing before | Landing at stop | Flight at stop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Separate pilots | 20,396 | 6/6 | 6/6 | 0 | 0.00 | 0.00 | 0.43 | 96.67% | 96.67% | 95.74% |
| Flight only | 20,500 | 0/6 | 0/6 | 491,520 | 120.00 | 48.13 | 1.52 | 0.00% | 15.33% | 0.85% |
| Rehearsed both | 20,500 | 6/6 | 6/6 | 0 | 0.00 | 0.00 | 0.39 | 94.33% | 94.33% | 96.32% |

### Forced practice

Even an immediately successful pilot received eight PPO updates on 32,768 actions as a separate test. This cost is excluded from time to first pass. Flight completion requires all 12 beacons on 512 held-out tight courses.

| Start | Landing before | Landing after | Flight before | Flight after | Extra PPO s |
|---|---:|---:|---:|---:|---:|
| Separate pilots | 96.67% | 92.00% | 95.74% | 95.74% | 3.25 |
| Flight only | 0.00% | 0.00% | 96.16% | 86.52% | 3.16 |
| Rehearsed both | 94.33% | 94.33% | 96.32% | 94.60% | 3.07 |

## Can sleep recover a lost skill without another game?

Fixed notes and Saved teacher each start from the same flight-only weights at zero return practice. The former uses 256 fixed FP16 examples, the latter can query the original lander on new synthetic states. Rehearse again starts from the joint pilot after eight forced updates and attempts to recover flight. All three end with one 20,500-byte actor.

| Replay source | Offline updates | Training s | Passes | Test return | Landing | Flight |
|---|---:|---:|---:|---:|---:|---:|
| Fixed notes | 512 | 0.073 | 6/6 | 262.8 | 95.00% | 93.82% |
| Fixed notes | 3,072 | 0.426 | 6/6 | 266.0 | 96.00% | 96.03% |
| Saved teacher | 512 | 0.072 | 6/6 | 266.9 | 96.00% | 94.21% |
| Saved teacher | 3,072 | 0.413 | 6/6 | 266.0 | 96.00% | 95.87% |
| Rehearse again | 512 | 0.073 | 6/6 | 262.6 | 94.33% | 96.35% |
| Rehearse again | 3,072 | 0.418 | 6/6 | 262.7 | 94.33% | 96.26% |

The offline learner took 2.843 s to initialize once. The fixed notes took an additional 29.81 ms on average to create. The 512-step point includes upfront synthetic data generation for the full 3,072 steps. Replay has no new simulator actions for training. Checks and tests still use simulator episodes.
