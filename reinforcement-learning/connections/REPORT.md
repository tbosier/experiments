# Learning through the connections

[Method](DESIGN.md) · [Timing and final scores](scores.csv) · [Matrix history](matrices.csv) · [Interventions](probes.csv)

![Connection strength through training and paired landing outcomes](comparison.png)

## How much training did it take?

Each row averages 12 separate single-pilot runs to the second consecutive check at 200 points. Each check uses the same 16 validation starts. Time includes rollouts and optimization. Total seconds include both lessons when used. The last column also counts the time spent checking scores.

| Allowed actor changes | Qualified | Lesson steps | Lander steps | Total steps | PPO updates, lessons + lander | Lander seconds | Total seconds | With checks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch | 12/12 | 0 | 270,336 | 270,336 | 0 + 66.00 | 23.70 | 23.70 | 26.84 |
| Tune everything | 12/12 | 98,304 | 51,883 | 150,187 | 48 + 12.67 | 4.15 | 13.04 | 13.66 |
| Tune only cross-connections | 12/12 | 98,304 | 38,229 | 136,533 | 48 + 9.33 | 2.88 | 11.77 | 12.16 |
| Keep cross-connections at zero | 12/12 | 98,304 | 46,421 | 144,725 | 48 + 11.33 | 3.95 | 12.84 | 13.37 |

Lesson time averaged 8.89 s. 12/12 repeated lesson pairs matched the published weights bit for bit. All three transfer conditions start at those published weights. Lesson PPO uses 128 optimizer steps per update and the full simulator uses 96. Unqualified runs count at the cap. The one-time 261.64 s planner call is separate.

| Saving over scratch | Total steps, 95% interval | Total training seconds, 95% interval |
|---|---:|---:|
| Tune everything | +120,149 [+62,805, +177,493] | +10.65 [+5.13, +16.74] |
| Tune only cross-connections | +133,803 [+90,112, +182,955] | +11.92 [+7.35, +17.27] |
| Keep cross-connections at zero | +125,611 [+76,459, +180,224] | +10.85 [+5.83, +16.55] |

## After the full budget

All trained pilots used 589,824 actions including lessons. Full tuning reproduced 12/12 archived pilots bit for bit. The tests use 100 fresh starts shared across methods and seeds. Scratch and post-training interventions use the published networks. Other training rows use the new runs.

| Policy | Return | Landed | Difference from scratch in percentage points, 95% interval |
|---|---:|---:|---:|
| Scratch | 264.29 | 96.58% | +0.00 [+0.00, +0.00] |
| Untuned combination | 240.92 | 84.83% | -11.75 [-28.75, +1.17] |
| Tune everything | 268.36 | 96.08% | -0.50 [-4.17, +4.08] |
| Tune only cross-connections | 267.59 | 97.25% | +0.67 [-2.75, +5.25] |
| Keep cross-connections at zero | 266.42 | 95.92% | -0.67 [-6.67, +5.08] |

## What developed between the specialists?

The block names follow the original specialists. Training every weight can change the roles of these units. The first nonzero measurement occurs after one PPO update. The last three columns measure how many singular directions carry 90%, 95% and 99% of squared weight magnitude, averaged over seeds.

| Training | Direction | Update | Norm | Stable rank | Entropy rank | Top share | k90 | k95 | k99 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tune everything | Steering → throttle | 1 | 0.126 | 1.25 | 3.91 | 82.2% | 1.75 | 2.17 | 3.42 |
| Tune everything | Steering → throttle | 8 | 0.337 | 1.28 | 4.49 | 80.9% | 2.08 | 2.42 | 4.08 |
| Tune everything | Steering → throttle | 120 | 1.109 | 1.72 | 5.82 | 62.8% | 2.67 | 3.33 | 4.92 |
| Tune everything | Throttle → steering | 1 | 0.174 | 1.50 | 6.73 | 68.5% | 2.50 | 3.17 | 5.33 |
| Tune everything | Throttle → steering | 8 | 0.562 | 1.59 | 6.13 | 64.5% | 2.67 | 2.92 | 4.67 |
| Tune everything | Throttle → steering | 120 | 1.466 | 1.84 | 6.68 | 57.5% | 2.92 | 3.50 | 5.08 |
| Tune only cross-connections | Steering → throttle | 1 | 0.177 | 1.06 | 2.69 | 94.8% | 1.25 | 1.50 | 2.33 |
| Tune only cross-connections | Steering → throttle | 8 | 0.530 | 1.05 | 2.61 | 95.3% | 1.17 | 1.50 | 2.25 |
| Tune only cross-connections | Steering → throttle | 120 | 3.139 | 1.05 | 2.61 | 95.6% | 1.17 | 1.33 | 2.00 |
| Tune only cross-connections | Throttle → steering | 1 | 0.351 | 1.32 | 5.28 | 77.0% | 1.92 | 2.50 | 4.17 |
| Tune only cross-connections | Throttle → steering | 8 | 1.548 | 1.18 | 4.42 | 86.7% | 1.50 | 2.17 | 3.50 |
| Tune only cross-connections | Throttle → steering | 120 | 7.750 | 1.17 | 4.69 | 86.1% | 1.67 | 2.33 | 4.00 |

**Tune everything** had a larger throttle → steering norm in 9/12 runs. The mean difference was +0.357 [+0.118, +0.606].

**Tune only cross-connections** had a larger throttle → steering norm in 12/12 runs. The mean difference was +4.610 [+3.604, +5.650].

## Change the trained pilot, with no further learning

Each intervention starts from the intact, fully tuned policy. The rank tests keep the largest singular directions of each off-diagonal block and leave every other weight untouched.

| Intervention | Return | Landed | Difference from intact in points, 95% interval |
|---|---:|---:|---:|
| Intact | 268.36 | 96.08% | +0.00 [+0.00, +0.00] |
| Cut steering → throttle | 268.14 | 96.33% | +0.25 [-0.50, +1.00] |
| Cut throttle → steering | 267.09 | 95.67% | -0.42 [-1.25, +0.42] |
| Cut both | 267.33 | 95.83% | -0.25 [-1.42, +0.92] |
| Rank 1 each | 268.23 | 96.42% | +0.33 [-0.58, +1.25] |
| Rank 4 each | 268.54 | 96.00% | -0.08 [-0.75, +0.58] |
| Rank 8 each | 268.32 | 96.00% | -0.08 [-0.33, +0.17] |

## Store only a change to the frozen specialists

Here PPO learned only the two blocks. Compress them after training. Each rank adds four 32-element float32 vectors. Dropping the update restores every parameter at handoff. The original combined actor must be available. A dense deployment copy still uses 19,984 bytes.

| Stored change | Extra bytes | Return | Landed | Difference from uncompressed in points, 95% interval |
|---|---:|---:|---:|---:|
| Two dense 32 × 32 blocks | 8,192 | 267.59 | 97.25% | +0.00 [+0.00, +0.00] |
| Rank 1 per block | 512 | 259.94 | 95.58% | -1.67 [-3.58, +0.08] |
| Rank 4 per block | 2,048 | 268.53 | 97.58% | +0.33 [-0.42, +1.25] |

## Do the original lessons still work?

Each policy ran 512 episodes of each source lesson per seed with the original sensor mask and action choices. Higher returns are better within a lesson. Agreement compares the greedy action to the handoff policy on states visited by the tested pilot.

| Policy | Steering return | Steering agreement | Throttle return | Throttle agreement |
|---|---:|---:|---:|---:|
| Handoff | -0.351 | 100.00% | +0.469 | 100.00% |
| Tune everything | -2.471 | 56.02% | -0.475 | 74.71% |
| Tune only cross-connections | -3.603 | 39.86% | -0.702 | 71.58% |
| Keep cross-connections at zero | -3.575 | 44.90% | -0.736 | 71.42% |
| Tune everything then cut both | -2.210 | 56.96% | -0.345 | 75.49% |

## Can we choose specialists using only their original grades?

Selecting the best on each original drill picked steering seed 49 and throttle seed 47. That pairing scored 208.1 points with 68.75% landings. The mean over [all 144 pairings](pairs.csv) was 233.1 with 80.19% landings. The chosen pair ranked 102 of 144 by return.

This selection used 512 identical new starts per source drill. Every combination then faced the same 32 new landings before full-task training. Reusing each specialist in 12 pairs creates dependence. This single library tests a simple selection rule and leaves prediction of compatibility on a new library open.

All intervals resample paired training seeds 20,000 times, conditional on these starts and the fixed curriculum. These are exploratory comparisons without multiple-testing correction. Small differences cannot establish equivalence or superiority.
