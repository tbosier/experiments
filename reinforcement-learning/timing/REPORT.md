# The cost of adding a flying task

[Study design](DESIGN.md) · [Each seed and method](scores.csv) · [Run configuration](protocol.json)

![Training time and success on both tasks](comparison.png)

Each row averages 12 single-agent runs on NVIDIA GeForce RTX 5090. Scratch learns a new flight policy and keeps the same original landing pilot available. Transfer starts the flight policy from the planner’s three trained networks. Sleep copies both teachers into one smaller network after PPO. Each row uses the same 512 new routes and 100 new landing starts per seed.

## Cost after the old pilot is available

PPO uses 2,048 flight actions per update, with 20 optimizer steps per update. Sleep uses one optimizer step per batch of 256 synthetic states per task. No simulator actions are added by sleep. Times in seconds include training. The checks column adds flight setup and validation through the selected checkpoint.

### At confirmation

| Method and sleep updates | Flight actions | PPO updates | PPO optimizer steps | PPO s | Sleep s | Total s | With checks s | Beacons / 12 | Finished | Landed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch | 46,421 | 22.67 | 453.3 | 2.004 | 0.000 | 2.004 | 3.044 | 11.802 | 97.09% | 97.83% |
| Transfer | 9,557 | 4.67 | 93.3 | 0.424 | 0.000 | 0.424 | 0.776 | 11.165 | 87.70% | 97.83% |
| Transfer + 128 | 9,557 | 4.67 | 93.3 | 0.424 | 0.431 | 0.856 | 1.207 | 1.053 | 0.15% | 96.67% |
| Transfer + 512 | 9,557 | 4.67 | 93.3 | 0.424 | 1.709 | 2.133 | 2.485 | 10.985 | 85.03% | 97.92% |
| Transfer + 3,072 | 9,557 | 4.67 | 93.3 | 0.424 | 10.056 | 10.481 | 10.833 | 11.089 | 86.67% | 97.00% |

Before sleep the ratio of mean training times was 4.72×. Transfer saved 79.4% of new flight actions. All pilots qualified. The confirmation rule uses validation performance before sleep. Shorter sleep checkpoints can fall below the target.


| Comparison to scratch | Seconds saved | Flight completion change, percentage points | Landing change, percentage points |
|---|---:|---:|---:|
| Transfer | +1.579 [+1.316, +1.853] | -9.39 [-12.61, -6.25] | +0.00 [+0.00, +0.00] |
| Transfer + 128 | +1.148 [+0.862, +1.444] | -96.94 [-98.86, -94.63] | -1.17 [-2.25, -0.17] |
| Transfer + 512 | -0.130 [-0.498, +0.255] | -12.06 [-16.26, -8.38] | +0.08 [-0.67, +0.83] |
| Transfer + 3,072 | -8.477 [-9.473, -7.539] | -10.42 [-13.98, -7.10] | -0.83 [-1.50, -0.17] |

### After the full flight budget

| Method and sleep updates | Flight actions | PPO updates | PPO optimizer steps | PPO s | Sleep s | Total s | With checks s | Beacons / 12 | Finished | Landed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch | 262,144 | 128.00 | 2,560.0 | 11.172 | 0.000 | 11.172 | 16.094 | 11.974 | 99.63% | 97.83% |
| Transfer | 262,144 | 128.00 | 2,560.0 | 11.722 | 0.000 | 11.722 | 16.800 | 11.703 | 95.49% | 97.83% |
| Transfer + 128 | 262,144 | 128.00 | 2,560.0 | 11.722 | 0.415 | 12.137 | 17.215 | 1.876 | 1.86% | 95.25% |
| Transfer + 512 | 262,144 | 128.00 | 2,560.0 | 11.722 | 1.667 | 13.390 | 18.468 | 11.680 | 95.46% | 96.83% |
| Transfer + 3,072 | 262,144 | 128.00 | 2,560.0 | 11.722 | 9.275 | 20.997 | 26.075 | 11.696 | 95.64% | 97.75% |

| Comparison to scratch | Seconds saved | Flight completion change, percentage points | Landing change, percentage points |
|---|---:|---:|---:|
| Transfer | -0.550 [-1.029, -0.057] | -4.13 [-5.18, -2.99] | +0.00 [+0.00, +0.00] |
| Transfer + 128 | -0.965 [-1.441, -0.471] | -97.77 [-99.38, -94.94] | -2.58 [-3.75, -1.58] |
| Transfer + 512 | -2.217 [-2.676, -1.748] | -4.17 [-5.34, -2.78] | -1.00 [-1.67, -0.33] |
| Transfer + 3,072 | -9.825 [-10.515, -9.082] | -3.99 [-5.11, -2.73] | -0.08 [-0.92, +0.75] |

## What happens at stricter targets?

These additional targets were chosen after seeing early results. Each uses two successive validation scores, before sleep. Costs include the entire 262,144-action budget for each pilot that missed. Lower capped costs can conceal failures, so read them with the qualification counts.

| Mean beacons required | Scratch qualified | Transfer qualified | Scratch actions | Transfer actions | Scratch s | Transfer s | Seconds saved by transfer, 95% interval |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 12/12 | 12/12 | 46,421 | 9,557 | 2.004 | 0.424 | +1.579 [+1.316, +1.853] |
| 11 | 12/12 | 12/12 | 48,469 | 19,797 | 2.096 | 0.903 | +1.193 [+0.901, +1.502] |
| 11.5 | 12/12 | 12/12 | 51,883 | 48,469 | 2.242 | 2.142 | +0.099 [-0.914, +0.903] |
| 11.9 | 12/12 | 2/12 | 60,757 | 247,125 | 2.635 | 11.035 | -8.400 [-9.441, -7.188] |

## What if we start with no pilots?

The actual transfer source completed all 589,824 actions, including both lessons. Adding only its time to first qualification would undercount the work. The following are accounting estimates. They add the original CPU training times from 12 parallel workers to the new single-pilot GPU times. They exclude both one-time planning calls. The flight-only row solves just one task.

| Requested skills at the flight confirmation checkpoint | Source actions | New actions | Total actions | Total PPO updates | Offline updates | Training seconds | Landed | Finished flight |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Flight only | 0 | 46,421 | 46,421 | 22.67 | 0 | 2.00 | — | 97.09% |
| Two independent scratch agents | 589,824 | 46,421 | 636,245 | 166.67 | 0 | 66.21 | 96.58% | 97.09% |
| Landing curriculum and transfer | 589,824 | 9,557 | 599,381 | 172.67 | 0 | 77.14 | 97.83% | 87.70% |
| Transfer and shared sleep | 589,824 | 9,557 | 599,381 | 172.67 | 3,072 | 87.20 | 97.00% | 86.67% |

Scratch landing used 64.20 s. The curriculum pilot used 76.72 s, with 48 lesson updates and 120 full-task updates. The saved lesson design took 261.64 s to generate and the saved flight wiring took 430.81 s. Generating both once adds 692.45 s. The timing runs reuse them.

Two separate policies contain 91,156 bytes of float32 weights. Sleep uses 20,500 bytes and the full schedule processes 1,572,864 synthetic states per pilot. An earlier [separate 6-wide distilled pilot](../relay/REPORT.md) plus the lander used 20,396 bytes. File headers, code and archives are excluded.

Intervals use 20,000 paired resamples of the 12 training seeds. They condition on the environments, test starts, planner and machine. Wall time also depends on system load. These runs measure the price of retaining a second skill. Learning speed on a third task remains open.
