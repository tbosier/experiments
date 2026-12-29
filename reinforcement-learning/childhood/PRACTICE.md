# How much practice and sleep?

[Design](DESIGN.md) · [Before and after each session](repetition/practice.csv) · [Every offline checkpoint](repetition/dose.csv) · [Main results](REPORT.md)

![Integration and replay](practice.png)

Each comparison uses 24 new seeds, ten paired X and Y assignments per seed, and 512 test trips per town. The childhood group takes 128 preparation updates. X gets 32 PPO updates when present. Each Y session is one PPO update from 96 fresh trips, with three optimizer steps. All 16 sessions use 1,536 trips. X and Y have overlapping mechanics but independent ferry rules. Every assessment uses one network with no external lookup.

## How long to absorb an already trained skill?

First a temporary copy practices Y for 16 uninterrupted PPO updates. Freeze it and give its behavior on visited observations to a student still at the starting point. If X was learned, give the student the X teacher too. In this section one sleep lasts up to 128 optimizer steps. The student gets no new actions or rewards. Crossing times use mean Y success, sampled at every step through 64, then at 96 and 128. A dash means the group never reached that score at a check.

| Prior | First 80% | First 90% | First 95% | Teacher Y |
|---|---:|---:|---:|---:|
| No X | 49 | — | — | 89.30% |
| X only | 17 | 24 | — | 94.64% |
| Childhood + X | 6 | 10 | 12 | 99.79% |

| Student on Y | Initially | 4 steps | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| No X | 0.52% | 3.87% | 4.93% | 10.14% | 40.80% | 87.56% | 88.70% |
| X only | 22.01% | 39.77% | 56.17% | 78.56% | 93.07% | 94.51% | 94.66% |
| Childhood + X | 49.02% | 70.78% | 86.54% | 98.84% | 99.79% | 99.83% | 99.84% |

## Sleep between visits to Y

Continuous keeps Adam running. Practice only resets it every session to match the sleep groups. Replay starts each night from the just-practiced policy. Copy starts from the previous student, so the only way today's practice survives is through imitation. Both use the latest Y teacher on encountered Y states plus the fixed X teacher if present. With no X, rehearsing the already identical current policy has no learning signal and is omitted. All 64 at end matches the total offline step count of Replay 4. The order of those steps changes the policies that generate future experience.

Y columns show mean success after each indicated session. Both gives the fraction of runs scoring at least 80% in each town at session 16. Overnight measures mean change in Y across the 16 pairs of before and after scores, in percentage points. The full CSV includes all 16 pairs.

### No X

| Method | Y at 1 | Y at 2 | Y at 4 | Y at 8 | Y at 16 | X at 16 | Both | Overnight on Y |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uninterrupted PPO | 2.73% | 3.38% | 5.98% | 25.57% | 89.30% | — | — | +0.00 |
| Practice only | 2.73% | 4.17% | 7.32% | 26.92% | 83.59% | — | — | +0.00 |
| Copy 4 | 1.06% | 1.05% | 1.26% | 1.79% | 8.44% | — | — | -0.99 |
| Copy 16 | 2.59% | 3.71% | 5.72% | 22.92% | 82.02% | — | — | +0.99 |
| Copy 64 | 2.66% | 3.44% | 5.58% | 19.57% | 80.75% | — | — | +0.02 |

### X only

| Method | Y at 1 | Y at 2 | Y at 4 | Y at 8 | Y at 16 | X at 16 | Both | Overnight on Y |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uninterrupted PPO | 37.96% | 49.60% | 60.58% | 81.81% | 94.64% | 96.55% | 80.83% | +0.00 |
| Practice only | 37.96% | 50.14% | 62.01% | 85.14% | 92.74% | 96.00% | 81.67% | +0.00 |
| Replay 1 | 37.01% | 48.87% | 62.64% | 85.74% | 94.66% | 99.54% | 88.75% | +0.89 |
| Replay 4 | 38.15% | 49.95% | 62.42% | 83.54% | 92.94% | 99.78% | 86.25% | +0.01 |
| Replay 16 | 38.28% | 50.07% | 62.37% | 86.45% | 95.54% | 99.79% | 89.17% | +0.60 |
| Replay 64 | 38.05% | 50.48% | 61.82% | 84.69% | 94.72% | 99.80% | 88.33% | +0.51 |
| All 64 at end | 37.96% | 50.14% | 62.01% | 85.14% | 93.88% | 99.84% | 86.25% | +0.07 |
| Copy 4 | 37.52% | 46.51% | 54.57% | 69.51% | 81.35% | 99.29% | 62.08% | -0.83 |
| Copy 16 | 37.92% | 50.60% | 63.05% | 83.01% | 93.70% | 99.85% | 84.17% | +0.35 |
| Copy 64 | 38.14% | 50.29% | 61.67% | 83.67% | 95.25% | 99.82% | 87.50% | +0.35 |

### Childhood + X

| Method | Y at 1 | Y at 2 | Y at 4 | Y at 8 | Y at 16 | X at 16 | Both | Overnight on Y |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uninterrupted PPO | 68.75% | 78.82% | 87.86% | 97.94% | 99.79% | 90.63% | 87.08% | +0.00 |
| Practice only | 68.75% | 78.67% | 86.62% | 92.49% | 91.37% | 91.78% | 76.67% | +0.00 |
| Replay 1 | 68.24% | 78.12% | 88.42% | 94.70% | 93.61% | 99.64% | 89.58% | +3.37 |
| Replay 4 | 69.37% | 78.70% | 86.67% | 91.55% | 92.02% | 99.88% | 85.83% | -0.07 |
| Replay 16 | 69.40% | 77.77% | 89.05% | 93.60% | 94.93% | 99.88% | 91.67% | +1.10 |
| Replay 64 | 69.07% | 79.30% | 90.17% | 94.00% | 96.28% | 99.90% | 94.58% | +1.10 |
| All 64 at end | 68.75% | 78.67% | 86.62% | 92.49% | 93.07% | 99.90% | 88.33% | +0.10 |
| Copy 4 | 68.28% | 73.09% | 80.11% | 85.17% | 88.79% | 97.76% | 79.58% | +0.17 |
| Copy 16 | 69.06% | 80.09% | 89.09% | 96.35% | 98.02% | 99.88% | 97.50% | +1.54 |
| Copy 64 | 69.15% | 80.81% | 90.61% | 97.56% | 98.88% | 99.93% | 98.75% | +0.79 |

## Paired differences after childhood and X

Positive numbers favor the second method. The 95% intervals resample seed blocks with all ten assignments kept together.

| Reference → alternative | X change, points | Y change, points |
|---|---:|---:|
| Practice only → Replay 16 | +8.11 [+5.28, +11.46] | +3.56 [+0.55, +6.80] |
| Uninterrupted PPO → Replay 16 | +9.25 [+5.18, +14.19] | -4.87 [-6.59, -3.23] |
| Uninterrupted PPO → Copy 16 | +9.25 [+5.19, +14.17] | -1.78 [-3.07, -0.73] |
| Replay 4 → All 64 at end | +0.02 [-0.04, +0.08] | +1.05 [-1.50, +3.33] |
| Replay 16 → Replay 64 | +0.02 [-0.04, +0.09] | +1.35 [-1.00, +3.64] |
