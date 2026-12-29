# What if one network learns all ten towns together?

**A single 30 KB policy trained from scratch on all ten towns reached 98.55% success in 0.344 seconds.** It took exactly as much space as the agent that went through childhood, visited towns one at a time and rehearsed after each visit. The tenfold saving in the [earlier comparison](../REPORT.md) came from replacing ten separate policies with one.

The larger network earned its extra space early. It took about half the time to pass every town. With more practice, the smaller one scored higher.

[Continue to town eleven](../eleven/) to try these policies on a new rule without practicing in the old towns again. The follow-up includes reusable checkpoints for both widths.

[Full results](REPORT.md) · [Training code](../../src/child_mixed.py) · [Fixed budget data](scores.csv) · [Stopping data](stop/scores.csv) · [How the towns work](../DESIGN.md)

## How fast did one model learn?

In a separate set of 24 runs, we checked progress after every town update. We stopped as soon as **every town** scored at least 80% at the same time. All 24 runs of each method also cleared that bar on a separate test of 512 new trips per town.

| One network trained on all ten towns | Training actions | PPO updates | Training time | Time including checks | Test success |
|---|---:|---:|---:|---:|---:|
| 30 KB from scratch | 11,363 | 15.58 | 0.202 s | 0.247 s | 96.47% |
| 302 KB from scratch | 5,989 | 8.21 | 0.104 s | 0.126 s | 94.16% |
| 30 KB with childhood | 8,560 | 16 lessons + 5.42 town updates | 0.292 s | 0.307 s | 97.49% |

Childhood reduced the amount of **town practice** the small agent needed. If the agent already knew the lessons, its town training took only 0.069 seconds. Teaching those lessons cost 0.223 seconds up front. Counting that time, training from scratch was faster on these ten towns.

Each progress check used 256 trips per town. These checks add many simulated actions, shown separately in the [report](REPORT.md). They supplied no training examples.

## What if everyone gets 19,200 training actions?

We ran 24 paired trials with a fixed budget. It includes the 4,608 actions used for lessons wherever applicable. Times include all training and replay, excluding evaluation.

| One policy at deployment | Weight bytes | Train time | Test success |
|---|---:|---:|---:|
| All ten together from scratch | 30,224 | 0.344 s | 98.55% |
| All ten together from scratch, larger network | 301,804 | 0.350 s | 96.40% |
| Childhood, then all ten together | 30,224 | 0.472 s | 98.89% |
| Childhood, then one at a time | 30,224 | 0.494 s | 79.92% |
| Childhood, then one at a time with sleep | 30,224 | 0.749 s | 95.06% |

**When all the towns were available**, the small joint model did well on its own. Adding childhood changed success by +0.33 percentage points, with a paired 95% interval from −0.46 to +1.12. That leaves the benefit uncertain. With 64 updates, the small joint policy reached 99.77% in 0.813 seconds.

**When the agent could never revisit a town for practice**, sleep improved final success by 15.14 percentage points. It saved a running average of the action probabilities at previously visited observations and practiced matching those probabilities for 16 optimizer steps after each town. The extra 7,856 bytes of rehearsal data could be discarded at deployment.

## What was held constant?

- Each model saw 48 input features, had two ReLU layers and produced four action scores. The 64-unit layers give 7,556 parameters. The 249-unit layers give 75,451, close to the combined 75,560 parameters of ten small policies. Storage counts FP32 weights and biases. Training also needs optimizer state, activations and other buffers.
- Each seed fixes the ferry rules, initial trips and random draws used to sample actions. The first 1,920 trips cover 192 visits per town with balanced tides. The same trips appear in mixed batches or two consecutive updates per town. A joint batch always includes all ten towns. Agents without lessons can spend the extra 4,608 actions on the towns.
- Both sizes use the [same PPO settings](../../src/child_agent.py), including three optimization steps per update. We did no separate tuning for the larger network. Adam resets at the end of childhood and at each new town in the sequential runs. Sequential agents therefore face a different training schedule as well as different task access.
- Training used one policy at a time on an RTX 5090, with a warmup, randomized method order per seed and GPU synchronization around timed sections. Times include action selection, transitions, rewards, updates, lessons and any replay. They exclude startup, constructing shared inputs and random draws for the town trials, saving files and final testing. Subsecond timings vary with system load.
- Fixed trials used seeds 1201–1224. We then checked the early speed difference on seeds 1301–1324, with a 19,200-action limit. Training, validation and testing used disjoint start and goal pairs. These are fresh trips in **familiar towns**. This experiment cannot tell us how fast an eleventh town would be.

The [earlier sequential study](../) stopped each town individually when it passed. Its timings and final scores answer a different question.

## Reproduce

From the [reinforcement-learning directory](../../#quick-start) with CUDA PyTorch installed, run the following in a fresh output directory.

```sh
python src/child_mixed.py runs/joint --device cuda
python src/child_mixed.py runs/joint/stop --device cuda --first-pass
python src/child_mixed_report.py runs/joint
```

The full `python run.py childhood --device cuda` workflow includes both trials. To rebuild the published tables from the archived measurements without training, use `python run.py reports`.
