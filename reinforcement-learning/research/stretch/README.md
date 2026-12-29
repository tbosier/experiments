# Does practice on nearby targets help Stretch reach farther?

**Yes, in this two-axis simulation.** With 16 PPO updates to spend, Stretch passed **768 of 768** held-out reaches after eight updates nearby and eight farther away. Starting directly on the harder task produced **0 of 768** at update 16. In a longer run, fresh PPO passed the validation check at 28 updates on average. A simple proportional controller passed every reach with no training.

![Validation success by total PPO updates and the gripper's 3-D error during each attempt](reaching.svg)

## What changed?

The robot starts at rest above a table. It can lift and extend its arm. Every 100 ms the policy sees where the hand is relative to a virtual target in the vertical plane and sends two position corrections. We measure the 3-D distance from the target to the midpoint of the gripper tips. A reach passes if that distance is at most 2 cm at each of the final three samples of a 1.4-second attempt.

First, each goal coordinate varies by up to 10 cm. Then **both** coordinates change by 10.5–16.5 cm from the starting point, in independently chosen directions. At the same time, maximum corrections shrink by 20% for the lift and 30% for extension. All new goals fall outside the lesson area. Only actor weights transfer. A fresh critic and optimizer start the new task.

## Where does the benefit come from?

| Both changes, held-out goals | Prior + new updates | Mean training time | Successes | Mean final error |
|---|---:|---:|---:|---:|
| Fresh PPO | 0 + 8 | 3.44 s | 0 / 768 | 144.2 mm |
| Fresh PPO | 0 + 16 | 6.87 s | 0 / 768 | 66.8 mm |
| Unchanged actor | 8 + 0 | 3.61 s | 491 / 768 | 12.8 mm |
| Fine-tuned actor | 8 + 4 | 5.31 s | 735 / 768 | 8.9 mm |
| Fine-tuned actor | 8 + 8 | 7.00 s | 768 / 768 | 5.9 mm |
| Initial error repeated | 8 + 0 | 3.61 s | 0 / 768 | 121.6 mm |
| Proportional controller | 0 + 0 | 0 s | 768 / 768 | 4.4 mm |

All training times include the entire prior lesson. The unchanged actor succeeded **63.9%** of the time with no further practice. A small final error can still fail the three-sample test. After eight more updates, the actor also retained 768 of 768 successes on held-out nearby targets.

The original actor passed every test when either change was applied in isolation. Combining the changes lowered zero-shot performance. Feeding the initial error back for the whole episode eliminated every success. The comparison isolates the value of updated hand-to-goal observations. All arms still get low-level joint feedback.

## How much practice was needed?

At arrival and every two updates, we check 128 fixed validation goals per training seed. The first checkpoint with at least 116 successes qualifies. Every selected checkpoint is tested on 128 separate goals. Six seeds give 768 test attempts per condition. The original [16-update plan](PLAN.md) recorded all six fresh PPO runs as misses. After observing the early misses we specified a [longer baseline](FOLLOWUP.md) and reran fresh PPO from the same seeds through 48 updates.

| Mean cost to first qualifying check | Fresh PPO, longer run | Lesson then transfer |
|---|---:|---:|
| Training seeds that qualified | 6 / 6 | 6 / 6 |
| Prior updates | 0 | 8 |
| New updates | 28 | 3.33 |
| New training controls | 50,176 | 5,973 |
| Total training controls | 50,176 | 20,309 |
| Total training physics ticks | 2,508,800 | 1,015,467 |
| New training | 11.98 s | 1.42 s |
| Total training | 11.98 s | 5.03 s |
| Validation | 5.59 s | 1.00 s |
| Training plus validation | 17.56 s | 6.03 s |
| Held-out successes at selection | 757 / 768 (98.57%) | 717 / 768 (93.36%) |

**Fresh PPO used 2.38 times as much training time to qualify and missed 40 fewer test goals.** The average training saving including the lesson was 6.95 s. The 95% paired bootstrap interval was 6.34–7.68 s. The held-out success gap favoring fresh PPO was 5.21 percentage points, with a paired interval of 0.39–10.03 points. These exploratory intervals use all 46,656 ordered resamples of the six seed pairs. One transfer seed passed just 108 of 128 test goals at selection.

The longer run reproduced all original validation counts through update 16. At update 48, fresh PPO passed 768 of 768, with 3.3 mm mean final error and 20.38 s mean training. The rerun uses the same seeds and targets, so it adds no independent replications.

## Scope and costs

Both physics and training ran on an RTX 5090 with the [Stretch 3 table scene](../STRETCH.md) in MuJoCo Warp. One update contains 128 simulations × 14 decisions, or 1,792 controls and 89,600 physics ticks. A 2→16→2 actor contains **64 FP32 weights, 256 bytes raw or 774 bytes saved**. The critic adds 644 raw bytes during training. These figures omit optimizer state and simulation buffers.

Training clocks synchronize CUDA before and after each update and include resets, simulation, sampling and PPO. The reported training costs exclude setup, validation, testing and disk writes. Running every branch to its cap took 194.27 s for the six original pairs and 233.76 s for the six longer baselines. These sums include 47.53 and 49.01 s of setup respectively, with one discarded warm-up update per process. They exclude the development pilot, an interrupted startup, lock waits and imports.

The origin and goal plane are fixed. The actor receives exact target errors. It does not learn camera perception, base motion or grasping. No object has to move. The tighter command bounds are imposed at the controller interface, with the simulator's actuator model unchanged. The two-stage schedule also resets the critic and optimizer, so the equal-budget comparison cannot isolate the effect of easier initial targets from a restart. The result supports using easier practice when learning from rewards, with no evidence that PPO is needed for this particular reach.

[Per-seed costs and outcomes](trials.csv) · [Checkpoints and trajectories](results/) · [Reproduce and audit](REPRODUCE.md)
