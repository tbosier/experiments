# Control lessons and action effects on LunarLander-v3

![Comparison of learning time and transfer at two fixed lesson budgets](comparison.svg)

## How long did training take?

Six paired seeds. The first four rows compare starting from scratch with taking control lessons. The last two exchange methods between lessons and landing. Effect means PPO with the fitted engine-effect adjustment. The arrow points from the lesson algorithm to the LunarLander algorithm.

| Method | Passed | Passed immediately | Lesson s | Landing s | Total training s | Speed vs scratch | Checks s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scratch PPO | 5/6 | 0/6 | 0.000 | 28.184 | 28.184 | 1.00× | 3.951 |
| Scratch effect PPO | 6/6 | 0/6 | 0.000 | 24.153 | 24.153 | 1.17× | 3.349 |
| PPO → PPO | 6/6 | 4/6 | 1.241 | 1.036 | 2.277 | 12.38× | 0.534 |
| Effect → effect | 6/6 | 4/6 | 1.515 | 1.449 | 2.964 | 9.51× | 0.711 |
| PPO → effect | 6/6 | 4/6 | 1.241 | 1.451 | 2.691 | 10.47× | 0.737 |
| Effect → PPO | 6/6 | 4/6 | 1.515 | 0.893 | 2.408 | 11.70× | 0.659 |

Warm training on one NVIDIA GeForce RTX 5090. Timing includes real Box2D simulation on a serial CPU worker, action sampling and neural updates. Lesson time includes fusing the two policies. The shared lesson graph setup took 4.21 seconds. The original curriculum design call cost 261.64 seconds once. Neither is charged per pilot. Validation, diagnostic evaluations, process startup and saving are separate. Scratch PPO uses [saved trials](../return/) from another session with the same versions, GPU, seeds and initial weights. Differences in system load can affect the clocks. Use actions as the primary comparison.

| Method | Lesson updates | Landing updates | Fewer landing updates | Total updates | Landing actions | Total actions | Actions saved vs scratch |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scratch PPO | 0 | 68.00 | 0.00 | 68.00 | 278,528 | 278,528 | 0.0% |
| Scratch effect PPO | 0 | 66.67 | 1.33 | 66.67 | 273,067 | 273,067 | 2.0% |
| PPO → PPO | 48 | 2.67 | 65.33 | 50.67 | 10,923 | 109,227 | 60.8% |
| Effect → effect | 48 | 4.00 | 64.00 | 52.00 | 16,384 | 114,688 | 58.8% |
| PPO → effect | 48 | 4.00 | 64.00 | 52.00 | 16,384 | 114,688 | 58.8% |
| Effect → PPO | 48 | 2.67 | 65.33 | 50.67 | 10,923 | 109,227 | 60.8% |

Each specialist has 24 PPO updates of 2,048 actions. Each landing update uses 4,096 actions. Counts include failures at the 120-update cap. Landing actors all have 4,996 parameters or 19,984 bytes in FP32. The estimator is used only while learning.

## Did the pilots land?

Greedy policies must achieve a mean return of 200 on each of two 16-start validation sets. After selection we score 50 other starts per pilot. Landing success is a positive terminal reward. Passing a validation check does not guarantee every test flight lands.

| Method | Held-out mean return | Held-out landings |
|---|---:|---:|
| Scratch PPO | 230.33 | 94.67% |
| Scratch effect PPO | 213.69 | 88.00% |
| PPO → PPO | 242.82 | 91.00% |
| Effect → effect | 224.34 | 82.00% |
| PPO → effect | 237.36 | 85.00% |
| Effect → PPO | 229.99 | 83.00% |

### Landing updates by seed

| Seed | Scratch PPO | Scratch effect PPO | PPO → PPO | Effect → effect | PPO → effect | Effect → PPO |
|---|---:|---:|---:|---:|---:|---:|
| 41 | 48 | 104 | 8 | 16 | 8 | 8 |
| 42 | 120 (cap) | 48 | 0 | 0 | 0 | 0 |
| 43 | 80 | 72 | 0 | 0 | 0 | 0 |
| 44 | 48 | 32 | 0 | 8 | 0 | 8 |
| 45 | 64 | 48 | 8 | 0 | 16 | 0 |
| 46 | 48 | 96 | 0 | 0 | 0 | 0 |

### Differences between methods

Subtract the second method from the first. Negative values mean less work. Intervals resample paired training seeds 20,000 times. Six pairs leave very wide uncertainty. The held-out starts are shared across pilots.

| Comparison | Measure | Mean difference | 95% interval | Lower / tied / higher |
|---|---|---:|---:|---:|
| Effect → effect vs PPO → PPO | All actions | 5,461 | [-10,923, 21,845] | 1 / 3 / 2 |
| Effect → effect vs PPO → PPO | Training s | 0.687 | [-0.676, 2.082] | 1 / 0 / 5 |
| Scratch effect PPO vs Scratch PPO | All actions | -5,461 | [-136,533, 131,072] | 4 / 0 / 2 |
| Scratch effect PPO vs Scratch PPO | Training s | -4.031 | [-17.813, 9.520] | 4 / 0 / 2 |
| PPO → PPO vs Scratch PPO | All actions | -169,301 | [-267,605, -92,843] | 6 / 0 / 0 |
| PPO → PPO vs Scratch PPO | Training s | -25.907 | [-36.533, -17.857] | 6 / 0 / 0 |
| PPO → effect vs PPO → PPO | All actions | 5,461 | [0, 16,384] | 0 / 5 / 1 |
| PPO → effect vs PPO → PPO | Training s | 0.415 | [-0.329, 1.573] | 1 / 4 / 1 |
| Effect → effect vs Effect → PPO | All actions | 5,461 | [0, 16,384] | 0 / 5 / 1 |
| Effect → effect vs Effect → PPO | Training s | 0.556 | [0.000, 1.591] | 0 / 4 / 2 |

### What happens if we exclude failed pairs?

Only include seeds where both the method and scratch PPO qualified. This comparison shows how much the averages depend on failures. Conditioning on success can bias the comparison, so the capped estimates above are primary.

| Method | Pairs | Total actions | Scratch actions | Training s | Scratch s | Speed vs scratch |
|---|---:|---:|---:|---:|---:|---:|
| Scratch effect PPO | 5 | 288,358 | 235,930 | 25.602 | 23.358 | 0.91× |
| PPO → PPO | 5 | 111,411 | 235,930 | 2.487 | 23.358 | 9.39× |
| Effect → effect | 5 | 117,965 | 235,930 | 3.256 | 23.358 | 7.17× |

## Did the controls become useful sooner?

Time to reach 90% of each seed’s score improvement from its initial policy to its final ordinary specialist. Each check uses 1,024 simulated starts in the isolated lesson. Early scores can be very poor, making this relative threshold easy. Checks every four updates were planned. The finer exploratory replay matched every original checkpoint and evaluation exactly.

| Skill | Learner | Planned updates | Finer updates | Finer seconds | Final mean lesson return |
|---|---|---:|---:|---:|---:|
| Steering | Plain | 6.00 | 3.83 | 0.112 | -0.337 |
| Steering | Effect | 6.00 | 3.50 | 0.127 | -0.372 |
| Throttle | Plain | 4.00 | 1.00 | 0.025 | 0.541 |
| Throttle | Effect | 4.00 | 1.00 | 0.035 | 0.547 |

### Estimated engine effects after one real update

Contrast with coasting, averaged across both folds and six scratch effect pilots, in observation units per step. Estimates use airborne states close to upright. These are estimates from randomized actions, with no extra engine calls.

| Action | Horizontal velocity | Vertical velocity | Angular velocity |
|---|---:|---:|---:|
| 1 | -0.00976 | +0.00023 | +0.04005 |
| 2 | +0.00088 | +0.04491 | -0.00028 |
| 3 | +0.00958 | -0.00028 | -0.04068 |

## Additional test of earlier transfer

On the first six pairs, after 12 updates per specialist and before any landing training, ordinary pilots landed 32.67% and effect pilots landed 45.67%. We checked that early gap on 16 new pairs with 50 different real starts. These pilots received no landing updates. The times below are for training the two specialists alone.

| Per skill | Learner | Combined updates | Actions | Seconds | Landed | Return |
|---|---|---:|---:|---:|---:|---:|
| 12 | Plain | 24 | 49,152 | 0.640 | 58.38% | 182.87 |
| 12 | Effect | 24 | 49,152 | 0.781 | 65.62% | 210.96 |
| 24 | Plain | 48 | 98,304 | 1.262 | 73.88% | 205.72 |
| 24 | Effect | 48 | 98,304 | 1.537 | 79.12% | 216.56 |

At half practice, effect minus plain was +7.25 percentage points with a paired 95% interval of [-11.62, +28.00].

At full practice, effect minus plain was +5.25 percentage points with a paired 95% interval of [-19.25, +28.37].

[Protocol](PLAN.md) · [Follow-up](HOLDOUT.md) · [Reproduction](REPRODUCE.md) · [Seeds](trials.csv) · [Contrasts](differences.csv) · [Control trials](drills.csv) · [Physical effects](responses.csv) · [New students](holdout.csv)
