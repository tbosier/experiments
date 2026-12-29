# Dispatch maze measurements

The shortest legal eight-stop trip averages 63.50 moves across 4,096 held-out maps, ranging from 30 to 126. The mean deadline is 99.51 moves. A separate breadth-first solver checked both games on all 37,888 maps.

## How long does one agent take?

A [follow-up](SOLO.md) ran each policy alone, with 128 simultaneous environments, on 16 new paired seeds. The stopwatch includes every validation check. Stop at the second consecutive check at or above 90%, otherwise charge 512 updates. Pass counts use validation. Test scores use the saved stopping point. Total time adds the measured 256-update lesson for each reader.

| Start | Pass | Mean updates | Median | New actions | New seconds | Total actions | Total seconds | Test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch | 12/16 | 419 | 440 | 3,432,448 | 1.687 | 3,432,448 | 1.687 | 89.57% |
| Reader | 14/16 | 293 | 272 | 2,400,256 | 1.186 | 2,695,168 | 1.399 | 91.68% |

The complete reader path took less time in 9 of 16 pairs. GPU execution was already warm. In this run, compiling the dispatch training and evaluation functions took 39.16 s. Compiling the lesson took another 29.03 s. These are single observations of startup work. Neither includes Python startup, data preparation, initialization or disk writes. A one-off run that also needs to compile the lesson can take longer than starting from scratch.

| Pairs | Metric | Reader | Scratch | Difference | 95% paired interval |
|---|---|---:|---:|---:|---:|
| All (16) | Dispatch actions | 2,400,256 | 3,432,448 | -1,032,192 | [-1,490,944, -565,248] |
| All (16) | Dispatch seconds | 1.186 | 1.687 | -0.500 | [-0.724, -0.274] |
| All (16) | Actions incl. lesson | 2,695,168 | 3,432,448 | -737,280 | [-1,196,032, -270,336] |
| All (16) | Seconds incl. lesson | 1.399 | 1.687 | -0.287 | [-0.510, -0.060] |
| Both passed (11) | Dispatch actions | 2,132,899 | 3,133,812 | -1,000,913 | [-1,501,370, -500,457] |
| Both passed (11) | Dispatch seconds | 1.061 | 1.538 | -0.477 | [-0.722, -0.233] |
| Both passed (11) | Actions incl. lesson | 2,427,811 | 3,133,812 | -706,001 | [-1,206,458, -205,545] |
| Both passed (11) | Seconds incl. lesson | 1.274 | 1.538 | -0.264 | [-0.508, -0.020] |

## Main experiment

![Validation success over training](comparison.svg)

Four policies trained concurrently per group on one NVIDIA GeForce RTX 5090. Each time is the elapsed time for the group through that seed’s charged update, without dividing by four. These clocks include rollouts and PPO but exclude validation, setup, model saves and test evaluation. All phases continued through their caps for equal-budget comparisons. They took 83.17 s of synchronized training in total, including the navigation lessons. The recorded dispatch compilation step took 9.21 s.

All starts have 32,714 parameters (130,856 FP32 bytes). The old reader started at 99.61% on the original 4,096 lookup cases and cost 294,912 actions and 0.237 s. The navigator learned a single visible destination in 393,216 actions and 0.191 s and finished at 99.82% test success. The combined agent pays for both lessons.

Every update is 8,192 simulator actions. Validation runs at zero and every 16 updates on 1,024 maps. Pick the first checkpoint that confirms two consecutive passes or the final one on failure. Means and medians count failures at the cap. Halfway is at half the update budget. Moves / optimal averages the ratio on successful test episodes at the cap, first within seed, then over seeds. Blocked moves include failed episodes.

### Four pickups and four deliveries with progress rewards

| Start | Pass | Mean updates | Median | New actions | New seconds | Total actions | Total seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scratch | 10/16 | 432 | 472 | 3,538,944 | 1.657 | 3,538,944 | 1.657 |
| Reader | 15/16 | 286 | 240 | 2,342,912 | 1.112 | 2,637,824 | 1.349 |
| Navigator | 10/16 | 428 | 448 | 3,506,176 | 1.641 | 3,899,392 | 1.833 |
| Both | 12/16 | 352 | 288 | 2,883,584 | 1.355 | 3,571,712 | 1.783 |
| Frozen reader | 15/16 | 277 | 256 | 2,269,184 | 1.078 | 2,564,096 | 1.315 |

| Start | Test before | Validation halfway | Test at pass or cap | Test at cap | Old lookup at cap | Moves / optimal | Blocked moves |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scratch | 0.00% | 77.92% | 90.94% | 93.63% | 66.01% | 1.258 | 2.68 |
| Reader | 0.00% | 89.83% | 91.56% | 96.83% | 99.46% | 1.213 | 2.46 |
| Navigator | 0.00% | 67.07% | 83.38% | 85.63% | 78.03% | 1.280 | 2.00 |
| Both | 0.05% | 79.27% | 88.44% | 92.33% | 98.82% | 1.238 | 1.80 |
| Frozen reader | 0.00% | 90.31% | 91.38% | 96.99% | 99.61% | 1.209 | 2.11 |

#### Primary comparison

| Pairs | Metric | Reader | Scratch | Difference | 95% paired interval |
|---|---|---:|---:|---:|---:|
| All (16) | Dispatch actions | 2,342,912 | 3,538,944 | -1,196,032 | [-1,671,168, -679,936] |
| All (16) | Dispatch seconds | 1.112 | 1.657 | -0.546 | [-0.762, -0.311] |
| All (16) | Actions incl. lesson | 2,637,824 | 3,538,944 | -901,120 | [-1,376,256, -385,024] |
| All (16) | Seconds incl. lesson | 1.349 | 1.657 | -0.309 | [-0.525, -0.074] |
| All (16) | Full-budget test success | 96.83% | 93.63% | 3.20% | [-1.16%, 7.10%] |
| Both passed (9) | Dispatch actions | 2,344,732 | 3,058,347 | -713,614 | [-1,281,593, -145,636] |
| Both passed (9) | Dispatch seconds | 1.113 | 1.441 | -0.328 | [-0.586, -0.070] |
| Both passed (9) | Actions incl. lesson | 2,639,644 | 3,058,347 | -418,702 | [-986,681, 149,276] |
| Both passed (9) | Seconds incl. lesson | 1.350 | 1.441 | -0.091 | [-0.349, 0.167] |
| Both passed (9) | Full-budget test success | 97.49% | 97.54% | -0.05% | [-2.70%, 1.71%] |

### Same task with rewards only at the eight stops

| Start | Pass | Mean updates | Median | New actions | New seconds | Total actions | Total seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scratch | 7/16 | 482 | 512 | 3,948,544 | 1.841 | 3,948,544 | 1.841 |
| Reader | 15/16 | 357 | 336 | 2,924,544 | 1.383 | 3,219,456 | 1.620 |
| Frozen reader | 15/16 | 336 | 320 | 2,752,512 | 1.300 | 3,047,424 | 1.537 |
| Both | 14/16 | 392 | 376 | 3,211,264 | 1.518 | 3,899,392 | 1.946 |

| Start | Test before | Validation halfway | Test at pass or cap | Test at cap | Old lookup at cap | Moves / optimal | Blocked moves |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scratch | 0.00% | 35.88% | 84.97% | 85.96% | 58.73% | 1.296 | 2.43 |
| Reader | 0.00% | 84.03% | 91.52% | 95.84% | 99.67% | 1.243 | 2.01 |
| Frozen reader | 0.00% | 80.98% | 90.86% | 94.96% | 99.61% | 1.238 | 2.31 |
| Both | 0.05% | 70.88% | 88.57% | 92.22% | 98.94% | 1.260 | 2.18 |

### Four deliveries with no pickups

This easier control has a 192-update budget. Already successful agents must still confirm the zero-update check at update 16.

| Start | Pass | Mean updates | Median | New actions | New seconds | Total actions | Total seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scratch | 15/16 | 96 | 96 | 786,432 | 0.379 | 786,432 | 0.379 |
| Reader | 16/16 | 72 | 64 | 589,824 | 0.285 | 884,736 | 0.522 |
| Navigator | 16/16 | 105 | 96 | 860,160 | 0.415 | 1,253,376 | 0.606 |
| Both | 16/16 | 23 | 16 | 188,416 | 0.090 | 876,544 | 0.519 |

| Start | Test before | Validation halfway | Test at pass or cap | Test at cap | Old lookup at cap | Moves / optimal | Blocked moves |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scratch | 0.00% | 93.93% | 94.64% | 97.43% | 87.69% | 1.179 | 1.71 |
| Reader | 0.00% | 97.31% | 97.06% | 99.28% | 99.92% | 1.169 | 1.76 |
| Navigator | 0.00% | 93.87% | 95.60% | 98.70% | 83.89% | 1.155 | 1.56 |
| Both | 98.49% | 98.48% | 98.48% | 99.86% | 99.99% | 1.125 | 1.32 |

## Reading these numbers

Differences subtract scratch from reader. Each interval uses 20,000 percentile bootstrap resamples of paired seeds. Percentages in a difference column are absolute differences in rates. The both-passed comparison conditions on success and can select easier seeds. The primary analysis charges misses at the cap, so it estimates cost under a fixed stopping rule. Neither analysis estimates uncapped mean time to eventual success.

The four-at-once runs share clocks within a group. Their timing intervals describe seed variation with those measured clocks fixed. They do not measure hardware variability. The individual timing study repeats training on the same maps with new seeds. Both studies condition on this specific generator and interface. Secondary comparisons have no multiple-testing correction.

[Main seeds](trials.csv) · [Validation](curve.csv) · [Summary](summary.csv) · [Solo seeds](solo.csv) · [All paired differences](differences.csv) · [Data guide](REPRODUCE.md)
