# Measured results for offline consolidation

[Experiment design and reproduction](DESIGN.md) · [Run configuration](warehouse.json)

![Neural performance and the value of exact recall](sleep.png)

## Do the controllers still work without a memory read?

These scores use the 64 confirmation agents from the earlier study. Each sees 256 fresh menus per operation. A controller must pick the one correct option among four. Its neural reader can still misread an individual clause even when the controller combines the two predictions correctly.

| Balanced updates | AND | OR | XOR | Implication | Mean | Agents correct on all 16 internal cases |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 67.30% | 82.73% | 56.41% | 72.30% | 69.69% | 0/64 |
| 4 | 87.02% | 89.66% | 76.59% | 86.36% | 84.91% | 4/64 |
| 16 | 94.57% | 90.84% | 89.47% | 94.04% | 92.23% | 49/64 |
| 64 | 94.76% | 92.56% | 90.07% | 95.99% | 93.34% | 64/64 |
| 128 | 94.76% | 92.71% | 90.52% | 95.97% | 93.49% | 64/64 |
| 256 | 94.75% | 92.72% | 90.53% | 95.95% | 93.49% | 64/64 |

Balanced replay gained **+23.80 [+21.03, +26.67] percentage points** over the unchanged controller. With the same neural reader, the table scored 93.49%. Across 65,536 questions the network answered 61,269 correctly and the table answered 61,270 correctly.

| Replay schedule | 0 updates | 4 updates | 16 updates | 64 updates | 128 updates | 256 updates |
|---|---:|---:|---:|---:|---:|---:|
| Proportional to visits | 69.69% | 82.12% | 91.15% | 93.27% | 93.43% | 93.48% |
| All entries equally | 69.69% | 84.91% | 92.23% | 93.34% | 93.49% | 93.49% |
| Proportional to disagreement | 69.69% | 82.25% | 92.05% | 93.34% | 93.46% | 93.49% |

## What helps the next day?

The 128 evaluation worlds used identical events across methods. Entries show six-night means. The first column of numbers is cost per 1,000 visits, lower is better. The next four are hit rates. A new location can have a familiar pattern. The withheld pattern is a separate test on a warning combination absent from every training day. False alarms are the share of clear visits that prompted a pause.

| Policy | Cost | Routine | Warning at new location | Withheld warning | Local exception | False alarms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original network | 1095.62 | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Original + learned recall | 613.40 | 100.00% | 0.00% | 0.00% | 59.05% | 0.00% |
| Uniform replay | 475.21 | 100.00% | 94.28% | 59.24% | 20.73% | 0.50% |
| Uniform + frequent | 361.13 | 100.00% | 94.28% | 59.24% | 51.54% | 3.49% |
| Uniform + cost per visit | 322.55 | 100.00% | 94.28% | 59.24% | 58.76% | 0.52% |
| Uniform + total cost | 209.42 | 100.00% | 94.28% | 59.24% | 85.78% | 0.59% |
| Cost-weighted replay + total cost | 253.06 | 99.96% | 99.52% | 87.11% | 95.95% | 17.66% |
| Location votes + total cost | 218.85 | 100.00% | 95.41% | 62.89% | 82.42% | 0.08% |
| Learned replay | 540.01 | 99.81% | 99.94% | 71.48% | 1.92% | 0.66% |
| Learned replay + frequent | 372.43 | 99.86% | 99.94% | 71.48% | 44.96% | 3.38% |
| Learned replay + total cost | 206.57 | 99.81% | 99.94% | 71.48% | 83.77% | 0.71% |
| Learned replay + learned recall | 206.47 | 99.84% | 99.94% | 71.48% | 83.56% | 0.66% |
| Original + all locations | 351.30 | 100.00% | 0.00% | 0.00% | 98.75% | 4.09% |
| Learned replay + all locations | 168.87 | 99.93% | 99.94% | 71.48% | 98.78% | 4.36% |

With a limit of 8, learned recall kept 8.00 entries on average. 7.63 were persistent local exceptions. 0.26 were ordinary locations with a transient incident that day. The saved exceptions affected 1.74% of future decisions. The false alarm rate on the separately withheld quiet patterns was 3.14%.

### Cost saved by learned replay with learned recall

Positive numbers favor the learned pair with 8 slots. The comparison with total cost measures a simple heuristic on the same replayed network. Costs for all locations use a different decision rule as well as more storage.

| Comparator | Cost saved per 1,000 visits and paired 95% interval |
|---|---:|
| Original network | +889.15 [+857.57, +920.17] |
| Original + learned recall | +406.93 [+390.10, +424.34] |
| Uniform replay | +268.74 [+256.45, +281.43] |
| Uniform + frequent | +154.66 [+147.45, +161.88] |
| Uniform + cost per visit | +116.08 [+107.38, +125.17] |
| Uniform + total cost | +2.94 [-0.60, +6.49] |
| Cost-weighted replay + total cost | +46.58 [+42.81, +50.32] |
| Location votes + total cost | +12.38 [+9.12, +15.78] |
| Learned replay | +333.54 [+315.89, +351.17] |
| Learned replay + frequent | +165.95 [+158.71, +173.48] |
| Learned replay + total cost | +0.10 [-1.28, +1.52] |
| Original + all locations | +144.83 [+140.62, +148.96] |
| Learned replay + all locations | -37.60 [-40.53, -34.67] |

## Exploratory storage comparison

The neural policy stays fixed across budgets at each night. Every budget gets its own evolving set of exceptions. A positive difference in the last column favors selective recall over applying a cumulative cost rule to every location.

| Capacity | Entries used | True local exceptions kept | Cost | Cost saved vs all locations and paired 95% interval |
|---:|---:|---:|---:|---:|
| 0 | 0.00 | 0.00 | 540.01 | -371.14 [-389.10, -353.13] |
| 1 | 1.00 | 1.00 | 454.84 | -285.97 [-300.16, -271.94] |
| 2 | 2.00 | 2.00 | 393.52 | -224.65 [-236.27, -213.30] |
| 4 | 4.00 | 4.00 | 307.94 | -139.06 [-146.86, -131.50] |
| 8 | 8.00 | 7.63 | 206.47 | -37.60 [-40.53, -34.67] |
| 12 | 12.00 | 9.26 | 177.21 | -8.34 [-10.40, -6.24] |
| 16 | 15.96 | 10.08 | 163.98 | +4.89 [+3.18, +6.57] |
| 24 | 23.55 | 10.99 | 151.27 | +17.60 [+16.58, +18.62] |
| 32 | 29.76 | 11.23 | 149.16 | +19.71 [+18.85, +20.61] |
| 64 | 37.23 | 11.31 | 148.44 | +20.44 [+19.59, +21.34] |
| 128 | 37.80 | 11.31 | 148.39 | +20.49 [+19.65, +21.38] |

The cumulative rule received 3,057.2 distinct locations on average and 4,990.5 by night six. At capacity 128, the learned policy used at most 109 entries in any world on any night. Extra capacity helped until the curve flattened.

## How to read the uncertainty

Intervals are percentile bootstraps with 10,000 paired draws. The logic comparison resamples counterbalanced groups of four agents. Warehouse comparisons first average the six days within each world, then resample entire worlds. A single pair of trained memory managers is shared by all evaluation worlds. Intervals condition on those managers and the chosen environments. They do not cover variation from retraining the managers, choosing other task families, or comparing many methods. The storage sweep followed the initial eight-slot study.

The warehouse run took 19.7 s on the NVIDIA GeForce RTX 5090, including 7.5 s to prepare development examples and fit both managers. The three logic replay schedules ran together in 3.3 s. These are local training timings and exclude the later CPU verification and plots.
