# Can a walking robot notice a knee failure on its own?

**Yes, in this simulation.** Without a scheduled check, the robot identified a failed right knee after a median **60 ms** and completed **88.90%** of walks. The unchanged controller completed 7.16%. All six actors improved. The paired gain was 81.74 percentage points, with a 95% bootstrap interval of 67.64 to 90.56.

[Full results](RESULTS.md) · [Design](PLAN.md) · [All conditions](summary.csv) · [Per actor](by_actor.csv) · [By failure time](by_onset.csv) · [Individual trials](heldout/trials.npz) · [Reproduce](REPRODUCE.md)

## What changed?

We reused the [six PPO walkers](../results/walk/) trained on varied ground and then a disabled left knee. They can walk with either side disabled if we reflect the observations and commands for a **right** failure. Previously, we supplied the time to test the knees. Here the simulator silently changes one motor between 0.4 and 3.3 seconds into a five-second walk.

We trained one small [detector](development/detector.safetensors) to recognize healthy, left failure or right failure from each action and the robot's motion before and after it. The walking policies stayed frozen. We supplied the reflection transform and labeled examples of full failures during development. The detector gets no fault status, torque or clock during a test. It triggers after the same side scores at least 0.75 three times in a row.

## When does a physical test help?

The table covers a disabled right front knee. Every method got 3,072 paired starts, the same disturbances and 250 control commands. A pass requires 2.5 m of progress, staying upright and in the lane, and two foot cycles on at least three feet.

| Response | Walked | Fell | Correct side after onset | Median time to correct decision |
|---|---:|---:|---:|---:|
| No diagnosis | 7.16% | 87.37% | — | — |
| Use the passive detector immediately | **88.90%** | 8.92% | 99.97% | 60 ms |
| Flex and extend both knees, use response | 86.52% | 10.77% | 99.87% | 100 ms |
| Same commands, ignore diagnosis | 8.07% | 86.49% | — | — |
| Same commands, trust the original detector | 86.65% | 10.64% | 99.97% | 100 ms |
| Correct side and time supplied | 91.86% | 6.45% | 100% | 0 ms |

The test consumed two decisions and added little information for full failures. Its walking difference from passive monitoring was −2.38 percentage points, with a paired interval from −5.96 to +2.64. Test commands also change the gait, so even the controller given the correct side can sometimes be outperformed.

* **Healthy controls.** Passive monitoring raised one false alarm in 3,072 ordinary walks. In another 3,072 healthy walks with an extra sideways push, it raised 53. Checking the knee responses after the alarm led to zero final fault declarations in either group. All methods completed all ordinary healthy walks.
* **Partial failures.** With just 25% of right motor strength remaining, the passive detector achieved 99.02% walking success. The physical test identified that side in 69.43% of trials and walking success fell to 75.13%. Performing the same motions and keeping the detector's choice achieved 99.22%.
* **Left side.** The original actor already specializes in left failures. With that motor off it succeeded 99.32% of the time, versus 99.28% for the passive detector. This asymmetry matters when interpreting the right-side gain.
* **Trigger speed.** Reacting to one vote cut median correct diagnosis time to 20 ms on full right failures, but raised healthy false alarms to 13.83%. It also spent the one available alarm before 7.91% of right failures.

Development took 7.38 seconds and the 184,320 held-out simulations took 20.12 seconds on a warm RTX 5090. The detector file adds 53,860 bytes. The same six actors appear throughout, with fresh starts and event times in each stream. These results describe one shared detector and clean simulator readings. The model has simplified collisions and the controller handles a single change per episode. Hardware, different walking policies and multiple faults remain untested.
