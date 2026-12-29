# Can an agent benefit from childhood?

[Read the design](DESIGN.md) · [Practice and sleep](PRACTICE.md) · [All positions](scores.csv) · [Paired timing data](budget/scores.csv) · [Combined decisions](combined/scores.csv)

![Learning and retention in ten towns](comparison.png)

## Short childhood on new seeds

The shorter curriculum came from the timing sweep below. These are fresh results on 24 seeds, ten rotations of each order and ten towns per rotation. Every town requires at least one PPO update even if an untrained guess qualifies. A miss counts at the 32-update limit. All success columns use held-out trips except the validation qualification rate.

| Start and update rule | Prep actions | Town actions | Total actions | Total PPO updates | Offline steps | Qualified | Just learned | All ten at end |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Start over | 0 | 106,396 | 106,396 | 145.62 | 0 | 99.58% | 96.68% | 28.45% |
| Keep learning | 0 | 33,552 | 33,552 | 45.46 | 0 | 97.25% | 95.28% | 79.40% |
| Walking only | 4,608 | 28,126 | 32,734 | 54.06 | 0 | 97.92% | 93.73% | 78.27% |
| Childhood | 4,608 | 11,233 | 15,841 | 31.40 | 0 | 100.00% | 98.09% | 77.90% |
| Childhood + sleep | 4,608 | 10,442 | 15,050 | 30.33 | 160 | 100.00% | 97.71% | 98.26% |

Each PPO update takes three optimizer steps, using 96 trips per town batch or 288 actions in a childhood batch. Just learned measures the new town after any sleep. All ten at end uses **only the last actor**, with no saved specialists or replay table. Starting over can keep all ten specialists and score the same as its just-learned column, using ten times the actor storage and the town identity to choose a file.

| Method | Validation actions | Training + validation | Updates at town 1 | Updates at town 10 | Fewer at 10, 95% interval |
|---|---:|---:|---:|---:|---:|
| Start over | 303,179 | 409,575 | 14.56 | 14.56 | +0.00 [+0.00, +0.00] |
| Keep learning | 108,927 | 142,479 | 14.56 | 2.63 | +11.93 [+11.36, +12.51] |
| Walking only | 94,459 | 127,193 | 8.92 | 2.42 | +6.50 [+5.61, +7.39] |
| Childhood | 49,411 | 65,252 | 1.53 | 1.57 | -0.04 [-0.20, +0.14] |
| Childhood + sleep | 47,300 | 62,350 | 1.53 | 1.36 | +0.17 [+0.02, +0.36] |

Training cost counts experience used to update the policy. The separate validation budget counts all 256 trips per check from step zero through stopping, including any early checks that could not yet stop. These simulated checks can be expensive. Additional test and retention audits are diagnostic only.

### Paired comparisons

| Reference → alternative | Fewer training actions across ten | Final success change, percentage points |
|---|---:|---:|
| Start over → Childhood + sleep | +91,346 [+87,277, +95,537] | +69.80 [+68.41, +71.19] |
| Keep learning → Childhood | +17,710 [+13,570, +22,268] | -1.50 [-3.02, +0.02] |
| Walking only → Childhood | +16,893 [+12,941, +21,674] | -0.37 [-2.07, +1.55] |
| Childhood → Childhood + sleep | +792 [+523, +1,057] | +20.36 [+17.51, +23.06] |

Intervals here and in the sleep study resample whole seed blocks 10,000 times, keeping paired conditions and all rotations together. They cover the sampled environment family. The timing runs use separate seeds.

### Longer trip without local ferry rules

Combine all five panels with a six-move route on a larger board. The agent never trains on this trip. It still receives a distinct prompt at each station. The score before town one measures what the lessons already taught.

| Method | Before town 1 | After town 10 |
|---|---:|---:|
| Start over | 0.05% | 24.67% |
| Keep learning | 0.05% | 93.95% |
| Walking only | 2.70% | 92.74% |
| Childhood | 90.43% | 96.05% |
| Childhood + sleep | 90.43% | 98.98% |

## Single-agent time and curriculum length

Exploratory sweep on 12 fresh seeds on NVIDIA GeForce RTX 5090. One agent runs at a time with actual early exits, including lucky step-zero successes. Each row includes its own preparation time. There is no specialist library. Replay follows only towns with new training when an older teacher is available. All times in seconds are averages across the full ten-town run. They exclude cold starts, test audits and file I/O.

| Method | Lesson updates | Training actions incl. prep | Prep s | Town PPO s | Sleep s | Training s | Incl. checks s | Qualified | All ten at end |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Start over | 0 | 103,984 | 0.000 | 1.523 | 0.000 | 1.523 | 1.834 | 100.0% | 29.50% |
| Keep learning | 0 | 47,072 | 0.000 | 0.647 | 0.000 | 0.647 | 0.794 | 90.0% | 80.57% |
| With replay | 0 | 46,288 | 0.000 | 0.618 | 0.160 | 0.778 | 0.916 | 90.0% | 93.18% |
| Keep learning | 8 | 16,896 | 0.083 | 0.210 | 0.000 | 0.292 | 0.350 | 100.0% | 77.63% |
| With replay | 8 | 19,152 | 0.083 | 0.251 | 0.192 | 0.525 | 0.592 | 100.0% | 92.02% |
| Keep learning | 16 | 13,968 | 0.162 | 0.138 | 0.000 | 0.301 | 0.345 | 100.0% | 71.75% |
| With replay | 16 | 13,184 | 0.162 | 0.120 | 0.166 | 0.448 | 0.488 | 100.0% | 93.52% |
| Keep learning | 32 | 20,016 | 0.327 | 0.146 | 0.000 | 0.474 | 0.518 | 100.0% | 70.69% |
| With replay | 32 | 19,528 | 0.327 | 0.146 | 0.174 | 0.647 | 0.694 | 100.0% | 94.31% |
| Keep learning | 64 | 30,704 | 0.661 | 0.181 | 0.000 | 0.842 | 0.895 | 100.0% | 71.29% |
| With replay | 64 | 30,240 | 0.661 | 0.177 | 0.175 | 1.013 | 1.066 | 100.0% | 97.08% |
| Keep learning | 128 | 49,928 | 1.341 | 0.187 | 0.000 | 1.528 | 1.594 | 100.0% | 74.96% |
| With replay | 128 | 50,888 | 1.341 | 0.190 | 0.174 | 1.706 | 1.760 | 100.0% | 93.72% |

## Original seven comparisons

The initial run used 12 seeds, each with all ten cyclic rotations and 128 childhood updates for prepared agents. The memory versions save each specialist. On a new town they load the most recent policy with the most shared mechanics. Sleep also consolidates a mixture of previous policies into the new one. Restart from childhood starts each town with the same prepared weights.

### Stop at the first successful check

The first successful state carries forward. A town can qualify before any updates.

| Method | Training actions incl. prep | Updates to target per town | Entry success | Qualified | Just learned | All ten with last actor | Saved bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Start over | 103,008 | 14.08 | 0.58% | 100.00% | 96.77% | 26.71% | 302,240 |
| Keep learning | 35,799 | 4.83 | 35.83% | 95.58% | 93.85% | 76.03% | 30,224 |
| Childhood | 48,986 | 1.66 | 46.14% | 100.00% | 98.69% | 68.64% | 30,224 |
| Childhood + library | 48,943 | 1.66 | 46.82% | 100.00% | 98.98% | 66.18% | 302,240 |
| Childhood + library + sleep | 48,670 | 1.61 | 45.60% | 100.00% | 98.09% | 94.06% | 310,096 |
| Restart from childhood | 49,056 | 1.67 | 45.72% | 100.00% | 99.44% | 52.57% | 332,464 |
| Walking only | 95,050 | 7.78 | 36.24% | 87.58% | 89.52% | 72.39% | 30,224 |

### Same 32 updates for everyone

Everybody trains through the cap and carries that final state forward. Updates to target measures the first qualifying checkpoint within each run.

| Method | Training actions incl. prep | Updates to target per town | Entry success | Qualified | Just learned | All ten with last actor | Saved bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Start over | 233,472 | 14.08 | 0.58% | 100.00% | 99.72% | 27.35% | 302,240 |
| Keep learning | 233,472 | 7.17 | 39.00% | 92.00% | 97.20% | 79.98% | 30,224 |
| Childhood | 270,336 | 2.97 | 47.63% | 99.92% | 99.82% | 78.83% | 30,224 |
| Childhood + library | 270,336 | 2.87 | 48.89% | 99.92% | 99.76% | 74.09% | 302,240 |
| Childhood + library + sleep | 270,336 | 2.35 | 43.42% | 100.00% | 99.85% | 99.87% | 310,096 |
| Restart from childhood | 270,336 | 1.67 | 45.72% | 100.00% | 99.85% | 52.92% | 332,464 |
| Walking only | 270,336 | 8.54 | 40.33% | 86.33% | 94.52% | 78.63% | 30,224 |

Entry success uses the validation routes before any updates. Just learned uses held-out routes. Saved bytes include all policy tensors needed to keep separate versions where applicable and any accumulated replay table, excluding file headers, temporary optimizer state and study logs. The diagnostic network files store additional copies.

## Can two lessons answer a single new question?

Show the permission statement and market numbers at the same time. Under AND, accept if permitted and affordable. Under XOR, accept if exactly one condition holds. The agent receives reward only for its chosen action. There are 870 training pairs and 290 held-out pairs. Each of four truth combinations has equal weight. Always answering no scores 75% on AND and 50% on XOR. Each update uses 96 questions.

| Rule | Prior | Before | 1 update | 4 | 8 | 16 | 32 | 64 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| AND | Start over | 55.09% | 75.00% | 75.00% | 75.21% | 87.20% | 96.46% | 97.84% |
| AND | 128 walking | 53.92% | 67.85% | 77.95% | 83.51% | 89.04% | 92.79% | 95.56% |
| AND | 128 mixed | 73.12% | 86.44% | 93.51% | 95.88% | 98.54% | 98.06% | 98.82% |
| AND | 16 mixed | 74.53% | 84.02% | 91.54% | 95.20% | 96.54% | 97.38% | 98.06% |
| XOR | Start over | 50.23% | 50.88% | 52.90% | 58.35% | 80.29% | 95.77% | 98.40% |
| XOR | 128 walking | 50.09% | 50.62% | 52.83% | 55.93% | 63.62% | 72.65% | 78.89% |
| XOR | 128 mixed | 51.86% | 63.27% | 70.90% | 73.25% | 74.57% | 74.70% | 74.78% |
| XOR | 16 mixed | 50.29% | 60.02% | 67.19% | 71.75% | 73.22% | 74.29% | 74.71% |

At 64 updates the short childhood changed XOR accuracy by -23.69 [-24.22, -23.13] percentage points across 32 paired initializations on one fixed split. Transfer can help early and hurt later. This follow-up uses a single decision with different rules, so it tests how readily a policy adapts to a new relation between familiar inputs.
