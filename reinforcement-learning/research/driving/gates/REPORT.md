# Which designs passed?

The first seven stages formed the initial screen. After seeing how many passed, we added four harder gates on fresh samples. Rank was frozen before the last gate. No failed entry was tested in a later stage.

| Gate | Entered | Passed | Eliminated |
|---|---:|---:|---:|
| sanity | 576 | 576 | 0 |
| basic | 576 | 431 | 145 |
| unfamiliar | 431 | 423 | 8 |
| practice | 423 | 285 | 138 |
| retention | 285 | 254 | 31 |
| reversed | 254 | 229 | 25 |
| audit | 229 | 207 | 22 |
| short | 207 | 148 | 59 |
| switch | 148 | 144 | 4 |
| rank | 144 | 5 | 139 |
| sealed | 5 | 4 | 1 |

## Results on the last exam

Each score is the percentage of ticks within one unit of the center, averaged over 192 seed pairs. An agent can recover after leaving the road. The score allows repeated departures. Each arm saw the same test disturbances.

| ID | Earlier rank | Representation | Update | Arrival | +128 | Fresh 128 | Fresh 896 | Off road | Reversed +384 | Gate |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 431 | 1 | radial | recency | 88.20 | 87.73 | 79.61 | 88.34 | 1.67 | 88.87 | confirmed |
| 364 | 2 | radial | Q | 88.19 | 87.40 | 82.76 | 87.35 | 1.53 | 89.62 | failed |
| 317 | 3 | sphere | sqrtQ | 88.42 | 88.23 | 81.40 | 88.31 | 1.51 | 87.14 | confirmed |
| 418 | 4 | radial | huber | 87.59 | 87.77 | 76.64 | 87.78 | 1.66 | 86.24 | confirmed |
| 401 | 5 | radial | adaptive | 87.56 | 86.00 | 79.33 | 86.62 | 2.08 | 87.97 | confirmed |

Each learner got 768 prior transitions, then 128 on the new road. The two scratch columns match either new experience or the total budget. Reversal is a separate copy of the prior, retrained on reversed controls. A candidate can miss the gate if **its own scratch version is strong**. Compare absolute performance as well as the gap.

| ID | Gain over fresh 128 in points | Gain over fresh 896 in points | Prior µs | New µs | Fresh 128 µs |
|---:|---:|---:|---:|---:|---:|
| 431 | +8.11 [+7.02, +9.20] | -0.61 [-0.99, -0.23] | 14.70 | 2.48 | 2.45 |
| 364 | +4.64 [+3.76, +5.53] | +0.05 [-0.48, +0.58] | 14.27 | 2.42 | 2.39 |
| 317 | +6.83 [+5.90, +7.76] | -0.08 [-0.36, +0.21] | 14.57 | 2.48 | 2.45 |
| 418 | +11.13 [+10.05, +12.22] | -0.01 [-0.37, +0.34] | 14.61 | 2.48 | 2.45 |
| 401 | +6.67 [+5.52, +7.81] | -0.62 [-1.50, +0.25] | 13.73 | 2.32 | 2.29 |

Intervals use paired seed differences and an approximate 95% normal interval. The roads are fixed examples. Microsecond timings cover training only under four concurrent workers. The separate 896 and reversal timings are part of the job totals. Do not use these clocks to rank close candidates.

## Switching off simulator branches

Each row uses 256 new roads. Every learner gets 768 source outcomes. Ordinary training uses one action per visited state. The other two methods evaluate three actions per state, either with identical or independent simulated disturbances. The action that advances the car uses the original noise in both. All evaluations use frozen policies.

| ID | Ordinary | Shared | Independent | Shared minus ordinary, points | Shared minus independent, points | Off road ordinary → shared | Reversed at arrival, shared |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 317 | 89.51 | 90.21 | 89.96 | +0.70 [+0.44, +0.96] | +0.26 [+0.04, +0.47] | 1.79 → 1.08 | 35.00 |
| 401 | 89.46 | 89.62 | 89.43 | +0.16 [-0.28, +0.61] | +0.19 [-0.24, +0.62] | 2.33 → 1.20 | 35.21 |
| 418 | 89.53 | 89.57 | 89.39 | +0.04 [-0.30, +0.37] | +0.17 [-0.07, +0.42] | 2.93 → 1.13 | 35.10 |
| 431 | 89.46 | 89.72 | 89.99 | +0.26 [-0.05, +0.58] | -0.27 [-0.59, +0.04] | 1.77 → 1.16 | 35.41 |

The fixed feedback controller scored **90.72%** with **0.99%** off-road ticks, with zero learning. Reversed controls reduced it to 34.53%. These are invented dynamics, with no claim about driving on a real road.

## Counts by architecture

| Value | Entered | Passed first audit | Made exam | Confirmed |
|---|---:|---:|---:|---:|
| graph | 72 | 31 | 0 | 0 |
| mirror | 72 | 32 | 0 | 0 |
| neural | 72 | 1 | 0 | 0 |
| neural_mirror | 72 | 0 | 0 | 0 |
| radial | 72 | 31 | 4 | 3 |
| sphere | 72 | 24 | 1 | 1 |
| table | 72 | 38 | 0 | 0 |
| tiles | 72 | 50 | 0 | 0 |

## Counts by rule

| Value | Entered | Passed first audit | Made exam | Confirmed |
|---|---:|---:|---:|---:|
| ExpectedSARSA | 48 | 16 | 0 | 0 |
| Q | 48 | 17 | 1 | 0 |
| TDtrace | 48 | 13 | 0 | 0 |
| adaptive | 48 | 20 | 1 | 1 |
| advantage | 48 | 20 | 0 | 0 |
| huber | 48 | 22 | 1 | 1 |
| recency | 48 | 20 | 1 | 1 |
| relative | 48 | 16 | 0 | 0 |
| reward | 48 | 14 | 0 | 0 |
| sqrtQ | 48 | 25 | 1 | 1 |
| sqrtReward | 48 | 11 | 0 | 0 |
| sqrtShort | 48 | 13 | 0 | 0 |

## Counts by branch

| Value | Entered | Passed first audit | Made exam | Confirmed |
|---|---:|---:|---:|---:|
| 0 | 288 | 124 | 0 | 0 |
| 1 | 288 | 83 | 5 | 4 |
