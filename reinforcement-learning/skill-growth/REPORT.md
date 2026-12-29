# Does a broader education make the next game cheaper?

Six paired initializations, nine previously untrained combinations, one fixed recurrent PPO architecture. Each cell averages over the same games. The [analysis plan](PLAN.md) was committed before the main runs. The history window experiment below was added separately.

![Success before playing each combination and cost during practice](learning.svg)

## Give each student a separate copy for every game

The two groups at the bottom of the table spent exactly the same number of actions on preparation. The last one practiced the introductory six again, with matching optimizer restarts.

| Preparation | Before practice | Mean during practice | Passes | Updates charged | Game actions | Game time | At stop | At 160 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch | 1.11% | 21.55% | 17/54 | 139.3 | 1,140,812 | 2.21 s | 35.08% | 35.16% |
| 6 drills | 16.67% | 59.34% | 37/54 | 90.4 | 740,314 | 1.41 s | 68.84% | 68.99% |
| 12 drills | 49.31% | 80.26% | 47/54 | 56.0 | 458,752 | 0.88 s | 89.25% | 89.58% |
| 18 drills | 80.61% | 94.47% | 53/54 | 27.3 | 223,308 | 0.43 s | 97.45% | 97.87% |
| 24 drills | 87.35% | 95.05% | 52/54 | 25.2 | 206,317 | 0.40 s | 96.08% | 96.19% |
| 6 repeated | 12.24% | 49.48% | 33/54 | 109.0 | 893,231 | 1.70 s | 63.45% | 64.13% |

The mean during practice is the area under the validation curve over all 160 updates, divided by 160. The before, stop and final scores use the same 256 held-out test layouts per game, separate from validation. Passing requires at least 80% on 96 validation layouts at two consecutive checks, spaced 16 updates apart. The first check is before any game practice. We charge through confirmation and charge all 160 updates for a miss. At stop includes those misses. Everyone continued to 160. The minimum charge is 16 updates even for an agent that already wins.

Before any game practice, the 24-drill students already scored at least 80% on 46 of 54 test sets. An exploratory comparison restricted to the 17 seed and game pairs where both scratch and 24 drills passed gives 94.1 versus 16.0 updates (1.49 versus 0.25 s). The prepared students started at 99.77% on that subset. This comparison selects easier games and primarily measures confirmation.

### How consistent was the difference?

| Difference in average success during practice | Percentage points | Paired 95% interval | Higher in |
|---|---:|---:|---:|
| 24 drills minus Scratch | +73.50 | +66.10 to +81.43 | 6/6 seeds |
| 24 drills minus 6 repeated | +45.58 | +34.76 to +53.67 | 6/6 seeds |
| 24 drills minus 18 drills | +0.59 | -0.03 to +1.21 | 4/6 seeds |
| 6 drills minus Scratch | +37.79 | +28.85 to +46.68 | 6/6 seeds |
| Increasing minus 24 drills | -1.87 | -2.54 to -1.12 | 0/6 seeds |
| Balanced minus 24 drills | -1.31 | -2.36 to -0.32 | 1/6 seeds |

The first two contrasts are primary. Each seed contributes one difference averaged across the nine fixed games. Percentile intervals enumerate all 46,656 bootstrap resamples of six paired seed histories. The six seeds also cover six orders, one initialization per order. These intervals describe sensitivity across this small set of histories. They exclude uncertainty over new games or map banks.

### Count the cost of the education

| Preparation | Lesson updates | Lesson actions | Lesson time | One game with lessons | Nine games with lessons | Nine games time |
|---|---:|---:|---:|---:|---:|---:|
| Scratch | 0 | 0 | 0.00 s | 1,140,812 | 10,267,307 | 19.90 s |
| 6 drills | 192 | 1,572,864 | 3.10 s | 2,313,178 | 8,235,691 | 15.75 s |
| 12 drills | 384 | 3,145,728 | 6.15 s | 3,604,480 | 7,274,496 | 14.05 s |
| 18 drills | 576 | 4,718,592 | 9.22 s | 4,941,900 | 6,728,363 | 13.09 s |
| 24 drills | 768 | 6,291,456 | 12.29 s | 6,497,773 | 8,148,309 | 15.86 s |
| 6 repeated | 768 | 6,291,456 | 12.31 s | 7,184,687 | 14,330,539 | 27.57 s |

This stopping calculation pays for one preparation and reuses its weights for nine independent adaptations. It does not yield one final network trained on all nine games. A lower capped cost can coexist with a lower pass rate. Timings measure synchronized training on the RTX 5090 with three independent students in parallel. They exclude initialization, compilation, warm-up, evaluation and I/O. Three students share a measured block time. A single student run alone could take a different time.

### What did each student know after class?

| Lessons | Mean passed among taught | Mean passed among all 24 | Score on taught | Score on all 24 |
|---|---:|---:|---:|---:|
| 6 drills | 6.00/6 | 9.33 | 100.00% | 50.53% |
| 12 drills | 10.83/12 | 16.83 | 92.88% | 76.45% |
| 18 drills | 17.33/18 | 22.33 | 96.90% | 94.57% |
| 24 drills | 23.17/24 | 23.17 | 96.96% | 96.96% |
| 6 repeated | 6.00/6 | 8.50 | 100.00% | 46.53% |

A drill passes on at least 52 of 64 held-out starts. Every student takes all 24 quizzes, including ones it has yet to practice. The drills share mechanics. [Drill scores](drills.csv) include the seed and which exercises were assigned.

### Which new combinations worked?

| Game | Minimum interactions | Scratch passes | Scratch at 160 | 24 before practice | 24 passes | 24 at 160 |
|---|---:|---:|---:|---:|---:|---:|
| Shutter parcel | 2 | 5/6 | 99.09% | 99.48% | 6/6 | 100.00% |
| Shutter switch | 2 | 5/6 | 87.37% | 100.00% | 6/6 | 100.00% |
| Shutter delivery | 2 | 1/6 | 19.99% | 99.80% | 6/6 | 100.00% |
| Locked switch | 3 | 0/6 | 0.13% | 98.11% | 6/6 | 100.00% |
| Shutter pair | 3 | 4/6 | 66.80% | 99.93% | 6/6 | 100.00% |
| Obstructed switch | 3 | 2/6 | 39.97% | 100.00% | 6/6 | 100.00% |
| Locked parcel | 4 | 0/6 | 0.13% | 74.02% | 5/6 | 83.33% |
| Obstructed parcel | 4 | 0/6 | 2.99% | 82.42% | 6/6 | 100.00% |
| Locked delivery | 5 | 0/6 | 0.00% | 32.36% | 5/6 | 82.36% |

## Keep updating one network through nine games

Each sequence starts from the 24-drill checkpoint. The agent trains for 160 updates on every game, even after it passes. The independent fork starts the same game directly from that student's 24-drill checkpoint. Each game occurs twice in each third in the balanced order across six seeds. In increasing order each third has more required interactions, which may differ from empirical difficulty. These sequences share the same students and may share game order.

| Order | Positions | Before practice | Fork before | Updates charged | Fork updates | Mean during practice | Drill retention at end of third |
|---|---|---:|---:|---:|---:|---:|---:|
| Increasing | 1–3 | 99.48% | 99.76% | 16.0 | 16.0 | 99.99% | 82.92% |
| Increasing | 4–6 | 85.42% | 99.35% | 20.4 | 16.0 | 99.31% | 81.12% |
| Increasing | 7–9 | 37.72% | 62.93% | 56.0 | 43.6 | 80.26% | 82.57% |
| **Increasing total** | 1–9 | | | | | 52/54 passed | |
| Balanced | 1–3 | 76.67% | 78.45% | 37.3 | 37.3 | 86.82% | 89.78% |
| Balanced | 4–6 | 84.87% | 91.84% | 24.0 | 19.6 | 97.31% | 88.22% |
| Balanced | 7–9 | 73.03% | 91.75% | 24.9 | 18.7 | 97.09% | 80.74% |
| **Balanced total** | 1–9 | | | | | 52/54 passed | |

After the increasing sequence the single final policy averaged **91.08%** on the nine games. Its first eight games averaged 95.70% just after learning them and 90.02% at the end. The final policy passed 17.5 of 24 drills on average.

After the balanced sequence the single final policy averaged **84.63%** on the nine games. Its first eight games averaged 95.78% just after learning them and 82.77% at the end. The final policy passed 16.8 of 24 drills on average.

The stream is a fixed-budget training run. The later checkpoints include the full cost of the earlier games. Adding these capped costs would give a misleading estimate for an early-stopping stream, because stopping early would change the weights passed forward.

## How much history does the trained agent use?

This exploratory test changes inference only. For each decision we reconstruct the GRU state from zero using the most recent observations and the previous action input associated with each. The action preceding the first observation in the window stays visible. Nothing is retrained. The full-history scores must reproduce the original pre-practice test. Shortening history can take the model outside its training distribution. A loss here does not establish the minimum memory required by another agent.

| Observation window | All games before practice | Locked parcel | Locked delivery |
|---|---:|---:|---:|
| 1 | 65.36% | 0.46% | 0.13% |
| 2 | 76.53% | 26.95% | 7.10% |
| 4 | 84.59% | 61.52% | 22.14% |
| 8 | 87.18% | 72.59% | 32.29% |
| 16 | 87.28% | 72.46% | 33.27% |
| 32 | 87.30% | 73.57% | 32.23% |
| Full episode | 87.35% | 74.02% | 32.36% |

## What ran

- 98,752 distinct starting scenes under a key that ignores tile color and includes pose and pocket. Every scene was solved with legal actions by an independent full-information solver. The training sampler cycles through smaller pools to fill the same number of slots per task. The split holds out complete starts. Individual components such as door positions recur.
- 158 batches of 3 policies, 632,291,328 training actions, 403.78 seconds of synchronized training. This counts shared preparation just once and all fixed-budget branches and streams. The pilot, warm-up and evaluations are excluded.
- The network uses 44,695 FP32 parameters (178,780 bytes). Dropping the value head leaves 178,520 bytes. Each live episode needs 256 bytes of recurrent state in addition to its observation and previous action and reward. Training requires extra storage for optimizer state, rollouts and maps. Individual snapshots and logs are separate research artifacts.
- One PPO update collects 128 × 64 actions, then makes eight optimizer steps across four epochs. All six actions, symbols, colors, object rules, room geometries and the objective mapping stay in one family. The experiment measures recombination within that family.

[Reproduction and file formats](REPRODUCE.md) · [Per-game trials](trials.csv) · [Learning curves](curve.csv) · [Paired comparisons](differences.csv) · [Stream results](stream.csv) · [Retests](retention.csv) · [Context results](context.csv)
