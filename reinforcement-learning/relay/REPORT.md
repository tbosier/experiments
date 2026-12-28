# Transfer and retention measurements

[Watch two pilots](explorer.html) · [Design and reproduction](DESIGN.md) · [Planner output](wiring.json)

![Learning and retention on the tighter target](comparison.png)

## Reusing old weights

Training moves count the second successive check averaging at least 10 of 12 beacons. Checks run every 8,192 moves, beginning at zero, on 128 validation routes. An agent that starts above target still needs 8,192 moves to confirm. Initial, confirmation and final scores use the same separate 512 test routes. Each table averages 12 paired seeds. The names indicate which slots have trained weights. Other slots keep the planner’s wiring and fresh weights.

### Standard course, ±0.20

[All checkpoints by seed](scores.csv) · [Run details](run.json) · [CPU verification](verify.json)

| Initial policy | Before training / 12 | Completed at start | Moves to confirm | At confirmation / 12 | Final / 12 | Final completion |
|---|---:|---:|---:|---:|---:|---:|
| Scratch PPO | 0.170 | 0.00% | 36,181 | 11.887 | 11.996 | 99.93% |
| Scratch with infrequent pulses | 0.000 | 0.00% | 32,768 | 11.958 | 11.997 | 99.97% |
| Trained hidden layers, fresh output | 4.208 | 33.20% | 27,989 | 11.953 | 11.940 | 99.19% |
| Astra’s threshold alone | 12.000 | 100.00% | 8,192 | 12.000 | 11.998 | 99.97% |
| Wiring, all weights fresh | 0.000 | 0.00% | 26,624 | 11.943 | 11.942 | 99.12% |
| Steering | 0.000 | 0.00% | 19,797 | 11.960 | 12.000 | 100.00% |
| Throttle | 12.000 | 100.00% | 8,192 | 12.000 | 11.997 | 99.95% |
| Throttle + steering | 12.000 | 100.00% | 8,192 | 12.000 | 11.995 | 99.90% |
| Lander | 0.000 | 0.00% | 17,749 | 11.993 | 11.967 | 99.41% |
| Lander + steering | 0.000 | 0.00% | 16,384 | 11.997 | 11.969 | 99.56% |
| Lander + throttle | 12.000 | 100.00% | 8,192 | 12.000 | 11.997 | 99.95% |
| All three | 12.000 | 100.00% | 8,192 | 12.000 | 11.992 | 99.90% |

| Reference | Moves saved by using three trained skills, 95% interval | Earlier / tied / later |
|---|---:|---:|
| Scratch PPO | +27,989 [+25,941, +30,037] | 12 / 0 / 0 |
| Wiring, all weights fresh | +18,432 [+16,384, +20,480] | 12 / 0 / 0 |
| Throttle | +0 [+0, +0] | 0 / 12 / 0 |
| Astra’s threshold alone | +0 [+0, +0] | 0 / 12 / 0 |
| Lander | +9,557 [+8,192, +11,605] | 12 / 0 / 0 |

All 144 qualifying runs counted above reached the target within 262,144 moves. The three-skill policy saved 77.4% of new moves versus scratch. After the full budget, the completion difference for three skills minus scratch was -0.03 [-0.21, +0.13] percentage points.

The GPU batch took 23.1 s including evaluations, with 16.3 s for all training. Agents ran together. These are batch times. The one-off Astra call took 430.8 s and the original pilot had already used 589,824 training actions.

### Tight course, ±0.10

[All checkpoints by seed](precision/scores.csv) · [Run details](precision/run.json) · [CPU verification](precision/verify.json)

| Initial policy | Before training / 12 | Completed at start | Moves to confirm | At confirmation / 12 | Final / 12 | Final completion |
|---|---:|---:|---:|---:|---:|---:|
| Scratch PPO | 0.072 | 0.00% | 46,421 | 11.795 | 11.976 | 99.61% |
| Scratch with infrequent pulses | 0.000 | 0.00% | 44,373 | 11.367 | 11.845 | 97.72% |
| Trained hidden layers, fresh output | 2.330 | 11.75% | 36,864 | 11.605 | 11.826 | 97.51% |
| Astra’s threshold alone | 10.262 | 76.76% | 10,923 | 10.148 | 11.677 | 95.25% |
| Wiring, all weights fresh | 0.000 | 0.00% | 36,864 | 11.632 | 11.927 | 98.97% |
| Steering | 0.000 | 0.00% | 28,672 | 11.416 | 11.781 | 96.99% |
| Throttle | 10.842 | 83.56% | 8,875 | 11.321 | 11.743 | 96.14% |
| Throttle + steering | 10.840 | 83.38% | 8,875 | 11.174 | 11.718 | 95.54% |
| Lander | 0.000 | 0.00% | 27,307 | 11.446 | 11.697 | 95.23% |
| Lander + steering | 0.000 | 0.00% | 25,941 | 11.542 | 11.873 | 97.97% |
| Lander + throttle | 9.898 | 71.83% | 10,240 | 11.110 | 11.703 | 95.30% |
| All three | 9.984 | 72.82% | 9,557 | 11.197 | 11.742 | 95.98% |

| Reference | Moves saved by using three trained skills, 95% interval | Earlier / tied / later |
|---|---:|---:|
| Scratch PPO | +36,864 [+32,768, +40,960] | 12 / 0 / 0 |
| Wiring, all weights fresh | +27,307 [+23,893, +30,720] | 12 / 0 / 0 |
| Throttle | -683 [-2,048, +0] | 0 / 11 / 1 |
| Astra’s threshold alone | +1,365 [-1,365, +4,779] | 2 / 9 / 1 |
| Lander | +17,749 [+15,019, +20,480] | 12 / 0 / 0 |

All 144 qualifying runs counted above reached the target within 262,144 moves. The three-skill policy saved 79.4% of new moves versus scratch. After the full budget, the completion difference for three skills minus scratch was -3.63 [-5.60, -2.10] percentage points.

The GPU batch took 20.7 s including evaluations, with 14.0 s for all training. Agents ran together. These are batch times. The one-off Astra call took 430.8 s and the original pilot had already used 589,824 training actions.

## Sharing two tasks after offline replay

Each standard or tight flight teacher is the final three-skill policy. The replay test uses 100 fresh Box2D starts and 512 fresh routes per seed. A landing is the simulator’s positive terminal outcome. Flight completion requires all 12 beacons. The separate options reuse the original pilot unchanged. Bytes count float32 weights or five constants for the direct pulse rule. They exclude code, file headers, the original archive, training state and any task selector.

### Standard course

[All paired scores](sleep/scores.csv) · [Exported two-task agent](sleep/agent.safetensors)

| Serving arrangement | Total bytes | Lander return | Landed | Beacons / 12 | Finished course |
|---|---:|---:|---:|---:|---:|
| Original pilots | 91,156 | 270.2 | 96.58% | 11.995 | 99.90% |
| Shared, new task only | 20,500 | -296.8 | 0.25% | 11.996 | 99.92% |
| Shared, replay both | 20,500 | 269.4 | 96.25% | 11.996 | 99.92% |
| Keep lander + separate 32-wide | 25,492 | 270.2 | 96.58% | 11.993 | 99.89% |
| Keep lander + separate 6-wide | 20,396 | 270.2 | 96.58% | 11.996 | 99.93% |
| Keep lander + fixed rule | 20,004 | 270.2 | 96.58% | 12.000 | 100.00% |

Replay minus original pilot in percentage points was -0.33 [-1.00, +0.33] for landings and +0.02 [+0.00, +0.05] for flight completion. Replay minus the separate 6-wide student for flight completion was -0.02 [-0.05, +0.00] points.

### Tight course

[All paired scores](precision/sleep/scores.csv) · [Exported two-task agent](precision/sleep/agent.safetensors)

| Serving arrangement | Total bytes | Lander return | Landed | Beacons / 12 | Finished course |
|---|---:|---:|---:|---:|---:|
| Original pilots | 91,156 | 270.2 | 96.58% | 11.693 | 95.59% |
| Shared, new task only | 20,500 | -524.3 | 0.17% | 11.673 | 95.31% |
| Shared, replay both | 20,500 | 269.1 | 95.83% | 11.694 | 95.62% |
| Keep lander + separate 32-wide | 25,492 | 270.2 | 96.58% | 11.702 | 95.87% |
| Keep lander + separate 6-wide | 20,396 | 270.2 | 96.58% | 11.691 | 95.51% |
| Keep lander + fixed rule | 20,004 | 270.2 | 96.58% | 10.170 | 72.66% |

Replay minus original pilot in percentage points was -0.75 [-1.83, +0.25] for landings and +0.03 [-0.24, +0.29] for flight completion. Replay minus the separate 6-wide student for flight completion was +0.11 [-0.42, +0.63] points.

Intervals use 20,000 paired bootstrap resamples of the 12 source seeds. They condition on fixed test routes, curriculum, prompt and single planner response. They exclude variation across new prompts, task families and experiment designs. The tight course and the 6-wide comparison were added after the initial results. The fixed rule is identical for every seed.
