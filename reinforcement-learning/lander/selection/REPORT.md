# Do the memories teach the skill on their own?

[Design](DESIGN.md) · [Original proposal](PLAN.md) · [Per-trial scores](scores.csv) · [Paired differences](differences.csv) · [Model files](checkpoints.csv)

![The two main comparisons](comparison.svg)

Each policy gets 100 held-out LunarLander-v3 starts and 512 Drift Relay courses. Success means a positive landing terminal reward or all 12 beacons. The reward check requires mean return of at least 200 on each of two separate sets of 16 validation starts. Starts are paired within a seed. When comparing students we give them identical examples and targets.

The original checkpoints were 0, 64, 512 and 3,072 offline updates. We added [128 and 256](FOLLOWUP.md) after seeing early results. All four histories reproduced the surrounding weights exactly for each pilot. These are fixed-budget comparisons. We did not measure the exact update on which each pilot first passed.

## The original six notebooks

These are the original synthetic examples, with fresh tests. The flight teacher originally inherited landing knowledge. Former landers reproduced both archived weight checkpoints exactly for 6 of six seeds.

| Starting weights | Offline updates | Landing | Flight | Mean landing return | Passed reward check | Both ≥90% |
|---|---:|---:|---:|---:|---:|---:|
| Former lander | 0 | 0.00% | 95.96% | -472.5 | 0/6 | 0/6 |
| Fresh network | 0 | 0.00% | 0.00% | -487.6 | 0/6 | 0/6 |
| Flight practice only | 0 | 0.00% | 96.03% | -467.0 | 0/6 | 0/6 |
| Reset landing outputs | 0 | 0.00% | 95.96% | -375.9 | 0/6 | 0/6 |
| Former lander | 64 | 13.83% | 17.19% | -34.2 | 0/6 | 0/6 |
| Fresh network | 64 | 69.67% | 0.10% | 186.0 | 3/6 | 0/6 |
| Flight practice only | 64 | 1.17% | 75.72% | -101.4 | 0/6 | 0/6 |
| Reset landing outputs | 64 | 8.83% | 59.73% | -6.2 | 0/6 | 0/6 |
| Former lander | 128 | 49.00% | 34.70% | 113.3 | 0/6 | 0/6 |
| Fresh network | 128 | 83.00% | 0.07% | 229.0 | 6/6 | 0/6 |
| Flight practice only | 128 | 72.17% | 54.95% | 185.8 | 4/6 | 0/6 |
| Reset landing outputs | 128 | 72.33% | 56.93% | 186.2 | 1/6 | 0/6 |
| Former lander | 256 | 90.50% | 75.85% | 249.7 | 6/6 | 1/6 |
| Fresh network | 256 | 93.33% | 57.26% | 259.4 | 5/6 | 2/6 |
| Flight practice only | 256 | 94.83% | 94.92% | 262.9 | 6/6 | 5/6 |
| Reset landing outputs | 256 | 94.50% | 92.77% | 262.0 | 6/6 | 4/6 |
| Former lander | 512 | 95.67% | 93.55% | 265.0 | 6/6 | 4/6 |
| Fresh network | 512 | 94.67% | 94.34% | 263.1 | 6/6 | 4/6 |
| Flight practice only | 512 | 95.67% | 95.80% | 265.3 | 6/6 | 5/6 |
| Reset landing outputs | 512 | 95.33% | 95.21% | 264.7 | 6/6 | 4/6 |
| Former lander | 3,072 | 95.67% | 95.51% | 265.4 | 6/6 | 5/6 |
| Fresh network | 3,072 | 96.33% | 95.70% | 266.3 | 6/6 | 5/6 |
| Flight practice only | 3,072 | 95.83% | 95.90% | 265.9 | 6/6 | 5/6 |
| Reset landing outputs | 3,072 | 95.00% | 95.61% | 264.6 | 6/6 | 5/6 |

Each difference below is former minus the other student in landing percentage points. Brackets give a 95% paired bootstrap interval over pilots.

| Other student | 64 | 128 | 256 | 512 | 3,072 |
|---|---:|---:|---:|---:|---:|
| Fresh network | -55.83 [-77.50, -35.17] | -34.00 [-59.67, -10.83] | -2.83 [-4.33, -1.33] | +1.00 [-0.67, +2.50] | -0.67 [-1.83, +0.50] |
| Flight practice only | +12.67 [-0.33, +28.00] | -23.17 [-41.50, -6.00] | -4.33 [-6.50, -2.67] | +0.00 [-1.17, +1.17] | -0.17 [-1.33, +0.67] |
| Reset landing outputs | +5.00 [-5.83, +15.83] | -23.33 [-40.67, -6.33] | -4.00 [-6.50, -1.67] | +0.33 [-0.67, +1.17] | +0.67 [-0.17, +1.33] |

At which checkpoint did each pilot first reach 90% on **both** games? Counts below use the same tests as above. A student can subsequently fall below 90%.

| Student | 0 | 64 | 128 | 256 | 512 | 3,072 | Never observed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Former lander | 0 | 0 | 0 | 1 | 3 | 1 | 1 |
| Fresh network | 0 | 0 | 0 | 2 | 2 | 1 | 1 |
| Flight practice only | 0 | 0 | 0 | 5 | 0 | 0 | 1 |
| Reset landing outputs | 0 | 0 | 0 | 4 | 0 | 1 | 1 |

## 32 new pairs with independently trained flight teachers

These students see 256 uniform examples from a new synthetic pool per seed. The new flight teachers learned with PPO from scratch. Every student receives identical flight targets from a third student that only studied flight.

| Starting weights | Offline updates | Landing | Flight | Mean landing return | Passed reward check | Both ≥90% |
|---|---:|---:|---:|---:|---:|---:|
| Former lander | 0 | 0.03% | 99.15% | -468.6 | 0/32 | 0/32 |
| Fresh network | 0 | 0.00% | 0.00% | -506.0 | 0/32 | 0/32 |
| Flight practice only | 0 | 0.03% | 99.24% | -494.7 | 0/32 | 0/32 |
| Reset landing outputs | 0 | 0.00% | 99.15% | -478.7 | 0/32 | 0/32 |
| Former lander | 64 | 58.63% | 51.99% | 117.9 | 8/32 | 5/32 |
| Fresh network | 64 | 49.00% | 0.10% | 69.3 | 5/32 | 0/32 |
| Flight practice only | 64 | 1.75% | 87.81% | -271.0 | 0/32 | 0/32 |
| Reset landing outputs | 64 | 45.34% | 88.75% | 48.2 | 1/32 | 3/32 |
| Former lander | 128 | 78.41% | 77.15% | 193.4 | 17/32 | 6/32 |
| Fresh network | 128 | 79.47% | 23.27% | 195.3 | 15/32 | 0/32 |
| Flight practice only | 128 | 75.59% | 96.49% | 181.4 | 15/32 | 13/32 |
| Reset landing outputs | 128 | 84.31% | 95.14% | 220.0 | 26/32 | 21/32 |
| Former lander | 256 | 85.81% | 97.55% | 230.8 | 27/32 | 22/32 |
| Fresh network | 256 | 87.16% | 98.20% | 231.6 | 27/32 | 24/32 |
| Flight practice only | 256 | 88.25% | 99.11% | 237.9 | 28/32 | 26/32 |
| Reset landing outputs | 256 | 87.00% | 98.23% | 236.4 | 28/32 | 26/32 |
| Former lander | 512 | 87.78% | 99.01% | 238.0 | 28/32 | 27/32 |
| Fresh network | 512 | 85.91% | 99.04% | 233.9 | 28/32 | 24/32 |
| Flight practice only | 512 | 87.97% | 99.10% | 238.9 | 29/32 | 26/32 |
| Reset landing outputs | 512 | 88.25% | 99.10% | 238.5 | 29/32 | 25/32 |
| Former lander | 3,072 | 89.12% | 99.21% | 240.7 | 29/32 | 27/32 |
| Fresh network | 3,072 | 88.97% | 99.19% | 240.3 | 29/32 | 27/32 |
| Flight practice only | 3,072 | 88.16% | 99.21% | 239.9 | 28/32 | 26/32 |
| Reset landing outputs | 3,072 | 88.19% | 99.13% | 239.6 | 28/32 | 28/32 |

Each difference below is former minus the other student in landing percentage points. Brackets give a 95% paired bootstrap interval over pilots.

| Other student | 64 | 128 | 256 | 512 | 3,072 |
|---|---:|---:|---:|---:|---:|
| Fresh network | +9.62 [-2.34, +21.72] | -1.06 [-4.78, +2.59] | -1.34 [-5.06, +1.12] | +1.88 [-2.75, +8.06] | +0.16 [-0.84, +0.97] |
| Flight practice only | +56.88 [+44.91, +68.41] | +2.81 [-3.19, +9.12] | -2.44 [-6.03, +0.06] | -0.19 [-2.37, +1.75] | +0.97 [-0.19, +2.41] |
| Reset landing outputs | +13.28 [+0.44, +26.44] | -5.91 [-11.41, -1.59] | -1.19 [-2.75, +0.03] | -0.47 [-3.47, +1.78] | +0.94 [-0.25, +2.78] |

At which checkpoint did each pilot first reach 90% on **both** games? Counts below use the same tests as above. A student can subsequently fall below 90%.

| Student | 0 | 64 | 128 | 256 | 512 | 3,072 | Never observed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Former lander | 0 | 5 | 2 | 16 | 4 | 1 | 4 |
| Fresh network | 0 | 0 | 0 | 24 | 2 | 1 | 5 |
| Flight practice only | 0 | 0 | 13 | 13 | 1 | 0 | 5 |
| Reset landing outputs | 0 | 3 | 18 | 5 | 1 | 1 | 4 |

## Do the right answers matter?

These controls use the six original pilot pairs. Shuffling rotates all answers by 127 places. Omitting the landing objective leaves only flight rehearsal.

| Student | Landing supervision | Landing at 512 | Flight at 512 | Landing at 3,072 | Flight at 3,072 |
|---|---|---:|---:|---:|---:|
| Former lander | exact | 95.67% | 93.55% | 95.67% | 95.51% |
| Former lander | shuffled | 0.00% | 94.37% | 0.17% | 94.21% |
| Former lander | none | 0.00% | 95.96% | 0.00% | 96.00% |
| Fresh network | exact | 94.67% | 94.34% | 96.33% | 95.70% |
| Fresh network | shuffled | 0.00% | 92.15% | 0.00% | 94.43% |
| Fresh network | none | 0.00% | 95.28% | 0.00% | 96.13% |

## Selecting 64 examples from actual play

All 32 new pilots supplied 4,096 gameplay observations before the students learned flight. Each result is after 512 offline updates. We averaged five random draws per pilot. Both coverage selectors are deterministic given their input and perturbation seed.

| Student | Rule | Landing | Flight | Mean return |
|---|---|---:|---:|---:|
| Flight practice only | Random | 86.48% | 99.15% | 231.1 |
| Former lander | Random | 89.09% | 99.08% | 237.5 |
| Former lander | Coverage | 87.72% | 98.97% | 239.5 |
| Former lander | Weighted coverage | 88.59% | 98.99% | 240.7 |

| Paired difference in points | Landing [95% interval] | Flight [95% interval] | Landing wins / losses / ties |
|---|---:|---:|---:|
| Former minus flight-only, before practice | +0.00 [-0.09, +0.09] | -0.09 [-0.21, +0.01] | 1 / 1 / 30 |
| Weighted coverage minus random | -0.50 [-4.37, +2.08] | -0.09 [-0.26, +0.06] | 20 / 11 / 1 |
| Coverage minus random | -1.38 [-5.42, +1.52] | -0.11 [-0.32, +0.06] | 20 / 11 / 1 |
| Weighted minus coverage | +0.88 [-0.31, +2.53] | +0.02 [-0.10, +0.16] | 15 / 11 / 6 |
| Former minus flight-only, random | +2.61 [+0.48, +5.17] | -0.07 [-0.29, +0.15] | 21 / 10 / 1 |
| Weighted minus pre-rehearsal | +88.56 [+78.91, +96.03] | -0.15 [-0.41, +0.09] | 31 / 0 / 1 |

The proposed practical test **did not pass**. We required an average landing gain of at least five points over random, a positive lower interval bound, and a flight lower bound above −2 points. The history comparison uses uniform 64-note samples. All other selector and size comparisons are exploratory.

## What if we keep just 16 examples?

We chose this [exploratory follow-up](FOLLOWUP.md) after seeing four early pilots. We saved the first 16 examples of each existing 64-note order and gave the students the same number of updates. Both student types saw identical weighted examples at each size.

| Notes | Student | Selection | Landing | Flight | Mean return |
|---|---|---|---:|---:|---:|
| 16 | Former lander | Random | 63.31% | 99.03% | 120.3 |
| 16 | Former lander | Coverage | 78.94% | 99.18% | 208.2 |
| 16 | Former lander | Weighted coverage | 78.03% | 99.19% | 205.5 |
| 16 | Flight practice only | Weighted coverage | 67.81% | 99.15% | 144.5 |
| 64 | Former lander | Weighted coverage | 88.59% | 98.99% | 240.7 |
| 64 | Flight practice only | Weighted coverage | 88.62% | 99.32% | 240.3 |

| Landing difference in points | Mean [95% interval] |
|---|---:|
| Weighted minus random, 16 | +14.72 [+4.84, +24.09] |
| Coverage minus random, 16 | +15.62 [+5.90, +24.66] |
| Weighted minus coverage, 16 | -0.91 [-4.19, +2.03] |
| Former minus flight-only, weighted 16 | +10.22 [+1.62, +19.53] |
| Former minus flight-only, weighted 64 | -0.03 [-1.19, +0.97] |

## How much do the examples cost?

The screen used six archived pilots. Each cell shows landing / flight percentage after 512 updates. Headers give the uncompressed FP16 payload for one notebook. Random and balanced results average five draws per pilot.

| Pool | Selection | 16 · 384 B | 64 · 1,536 B | 256 · 6,144 B |
|---|---|---:|---:|---:|
| real | Random | 25.47% / 95.27% | 75.37% / 95.58% | 87.67% / 95.42% |
| real | Balanced by action | 44.60% / 95.36% | 87.13% / 95.55% | 93.93% / 95.18% |
| real | Most unstable | 23.17% / 95.31% | 50.50% / 94.14% | 73.83% / 95.90% |
| real | Coverage | 73.33% / 95.96% | 94.00% / 95.54% | 95.17% / 95.12% |
| real | Weighted coverage | 75.50% / 96.00% | 94.67% / 95.51% | 96.00% / 94.43% |
| synthetic | Random | 23.43% / 94.73% | 89.93% / 94.15% | 95.47% / 94.40% |
| synthetic | Balanced by action | 27.00% / 94.04% | 90.13% / 93.79% | 95.40% / 94.41% |
| synthetic | Most unstable | 23.00% / 95.21% | 93.50% / 94.24% | 96.00% / 94.92% |
| synthetic | Coverage | 61.00% / 94.30% | 90.00% / 95.35% | 95.67% / 94.56% |
| synthetic | Weighted coverage | 49.33% / 92.77% | 91.33% / 94.66% | 97.00% / 94.66% |

The six-pilot standard deviation for weighted minus random at 64 gameplay notes was 18.19 points. The new study used a fixed 32-pair budget. Its observed paired standard deviation was 9.76 points. Interpret the interval as achieved precision. Only source pilots were resampled, with 10,000 bootstrap draws.

## Keeping the complete networks

The following references use the same new pilots and tests. Separate pilots use the intact landing network and a separately distilled 412-byte flight model. Full rehearsal can query a saved 19,984-byte landing pilot for fresh synthetic targets.

| Method | Persistent landing examples or teacher | Deployed weights | Landing | Flight |
|---|---:|---:|---:|---:|
| Keep both pilots | Included in weights | 20,396 | 87.84% | 99.13% |
| Full rehearsal, 512 updates | 19,984 | 20,500 | 87.84% | 98.89% |
| Full rehearsal, 3,072 updates | 19,984 | 20,500 | 88.69% | 99.34% |
| Weighted gameplay, 512 updates | 1,536 | 20,500 | 88.59% | 98.99% |
| Random synthetic, 512 updates | 6,144 | 20,500 | 87.78% | 99.01% |

## How well did the original pilots land?

The intact landing teachers reached 90% on 25 of 32 seeds. The fixed PPO budget left some teachers weak. Imitation can reproduce a teacher's mistakes. Similar scores alone cannot show whether two pilots make the same decisions.

<details><summary>Show all landing rates on the same 100 test starts for each pilot</summary>

The first column of scores uses the unmodified landing teacher. The rest are former landers after 512 updates. Random scores average five draws.

| Pilot | Original | Random 64 | Coverage 64 | Weighted 64 | Random 16 | Coverage 16 | Weighted 16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 201 | 94.0% | 98.0% | 99.0% | 96.0% | 61.6% | 93.0% | 93.0% |
| 202 | 43.0% | 51.8% | 52.0% | 47.0% | 32.0% | 48.0% | 39.0% |
| 203 | 100.0% | 98.0% | 99.0% | 100.0% | 55.2% | 97.0% | 93.0% |
| 204 | 100.0% | 99.2% | 99.0% | 100.0% | 91.0% | 97.0% | 97.0% |
| 205 | 89.0% | 91.2% | 96.0% | 94.0% | 43.8% | 84.0% | 83.0% |
| 206 | 99.0% | 97.2% | 98.0% | 100.0% | 68.6% | 97.0% | 97.0% |
| 207 | 97.0% | 96.6% | 97.0% | 100.0% | 74.6% | 62.0% | 57.0% |
| 208 | 98.0% | 93.6% | 94.0% | 93.0% | 69.0% | 75.0% | 86.0% |
| 209 | 89.0% | 88.4% | 88.0% | 93.0% | 50.8% | 87.0% | 85.0% |
| 210 | 99.0% | 94.8% | 96.0% | 98.0% | 55.6% | 83.0% | 86.0% |
| 211 | 97.0% | 97.6% | 100.0% | 99.0% | 73.6% | 94.0% | 92.0% |
| 212 | 87.0% | 89.6% | 87.0% | 86.0% | 78.8% | 89.0% | 84.0% |
| 213 | 99.0% | 99.6% | 99.0% | 100.0% | 81.4% | 94.0% | 95.0% |
| 214 | 99.0% | 95.0% | 98.0% | 97.0% | 52.4% | 87.0% | 55.0% |
| 215 | 98.0% | 98.4% | 100.0% | 100.0% | 76.2% | 96.0% | 97.0% |
| 216 | 96.0% | 89.4% | 100.0% | 99.0% | 65.0% | 99.0% | 99.0% |
| 217 | 98.0% | 97.6% | 99.0% | 100.0% | 70.6% | 99.0% | 98.0% |
| 218 | 100.0% | 94.2% | 99.0% | 99.0% | 53.0% | 94.0% | 76.0% |
| 219 | 96.0% | 90.4% | 92.0% | 92.0% | 51.2% | 71.0% | 88.0% |
| 220 | 96.0% | 87.8% | 96.0% | 99.0% | 65.8% | 83.0% | 88.0% |
| 221 | 98.0% | 98.6% | 97.0% | 98.0% | 80.0% | 87.0% | 75.0% |
| 222 | 99.0% | 97.0% | 98.0% | 97.0% | 50.8% | 97.0% | 96.0% |
| 223 | 99.0% | 99.2% | 100.0% | 100.0% | 80.0% | 99.0% | 99.0% |
| 224 | 93.0% | 90.2% | 95.0% | 95.0% | 66.8% | 80.0% | 85.0% |
| 225 | 93.0% | 95.8% | 96.0% | 94.0% | 83.8% | 97.0% | 90.0% |
| 226 | 99.0% | 99.0% | 99.0% | 100.0% | 13.4% | 86.0% | 95.0% |
| 227 | 1.0% | 50.0% | 0.0% | 1.0% | 48.4% | 6.0% | 4.0% |
| 228 | 99.0% | 98.2% | 98.0% | 100.0% | 55.8% | 96.0% | 98.0% |
| 229 | 0.0% | 12.8% | 0.0% | 0.0% | 53.6% | 6.0% | 1.0% |
| 230 | 97.0% | 96.4% | 94.0% | 95.0% | 83.0% | 75.0% | 93.0% |
| 231 | 100.0% | 99.2% | 99.0% | 98.0% | 77.0% | 59.0% | 60.0% |
| 232 | 59.0% | 66.2% | 43.0% | 65.0% | 63.2% | 9.0% | 13.0% |

</details>

## Which actions survived selection?

A post-hoc check counts the highest stored action score in each real note. A missing action may still have a useful score in the other examples. The counts describe an association. They do not isolate why selection works. Each pilot supplied five random draws and one notebook per coverage rule.

| Notes | Rule | Missing either side jet | Missing both | Mean side-jet examples |
|---|---|---:|---:|---:|
| 16 | Random | 121/160 | 39/160 | 1.6 |
| 16 | Coverage | 0/32 | 0/32 | 5.4 |
| 16 | Weighted coverage | 0/32 | 0/32 | 5.3 |
| 64 | Random | 14/160 | 0/160 | 6.6 |
| 64 | Coverage | 0/32 | 0/32 | 17.3 |
| 64 | Weighted coverage | 0/32 | 0/32 | 17.5 |

[Inspect each notebook](contents.csv) or open [the offline viewer](explorer.html) in a browser.

## Timing on the RTX 5090

Only the six original notebooks were timed one student at a time. These are mean cumulative optimizer seconds, excluding data preparation, setup, testing and checkpoint writes.

| Student | 64 updates | 128 | 256 | 512 | 3,072 |
|---|---:|---:|---:|---:|---:|
| Former lander | 0.0087 | 0.0192 | 0.0382 | 0.0683 | 0.4072 |
| Fresh network | 0.0086 | 0.0192 | 0.0383 | 0.0675 | 0.3997 |
| Flight practice only | 0.0086 | 0.0194 | 0.0384 | 0.0671 | 0.3992 |
| Reset landing outputs | 0.0085 | 0.0194 | 0.0384 | 0.0666 | 0.4002 |

Preparing shared inputs for the archived notebooks took 0.008 s per pilot, with 4.93 s of one-time optimizer and graph setup. Intermediate timings come from a separate replay of the same trajectory. Other workloads were active on this machine. The evaluation time for each policy is recorded separately.

For the new pilots, stage timing includes the following costs.

- Both lessons for all 32 seeds ran in parallel in 36.70 s. Each had 98,304 lesson actions. An additional 65,536 full-game PPO actions took 8.47 s per pilot on average.
- Flight PPO for all 32 seeds ran in parallel in 21.90 s, with 262,144 actions per teacher. The subsequent 3,072 flight-only updates took 9.27 s for all 128 students combined.
- Collecting 4,096 real states and labeling them took 0.216 s per pilot. After collection, choosing 64 notes took 0.212 ms for uniform, 47.82 ms for coverage and 47.86 ms for weighted coverage. Peak allocated GPU memory during selection was 387.4 MiB including resident tensors.
- For each seed, 25 separate students rehearsed in parallel. Running the batch to 512 updates took 0.100 s on average plus 0.005 s to make all the flight targets and 1.77 s of one-time setup. Peak allocated GPU memory was 534.6 MiB. The batch timing is shared by its rows in the CSV.

The results contain 2,262 scored checkpoints. Including validation, Box2D scoring alone used 91,029,714 actions. No scoring data enters the loss. Recovery uses zero new simulator actions for training. The real-data notebooks require the earlier collection actions.
