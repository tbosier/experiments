# How much faster can a pilot learn LunarLander twice?

[Design and reuse](DESIGN.md) · [Full results](REPORT.md) · [Per-trial metrics](scores.csv) · [Saved weights and notes](checkpoints.csv)

**Could a novice do the same thing?** In the [follow-up](../selection/) we gave a fresh network the exact same 256 examples. We also tested which examples to save with a much tighter memory budget.

**Five of six pilots passed before taking a single training action in LunarLander.** They had already practiced steering and throttle in separate simplified worlds. The sixth took eight PPO updates. Starting from scratch took 68 updates on average, counting one pilot that hit the limit.

![First learning costs and retention of both skills after switching tasks](comparison.svg)

## What did the head start cost?

Counting both lessons, the pilots used **103,765 actions on average versus 278,528 from scratch**, a 63% saving. The base already landed on 90.3% of held-out starts. Once trained, it landed on 93.3%, close to scratch at 94.7%. Steering alone was the most useful single lesson by average action count, with wide variation across seeds.

With the base on disk, the new PPO work averaged **0.59 seconds versus 28.18 seconds**. Checking progress added 0.56 and 3.95 seconds respectively. The two lessons took 14.77 seconds together in the earlier CPU run. Adding that to the current GPU time gives a rough 15.36 seconds. Designing the lessons with the planner cost another 261.64 seconds once. Reuse matters if you count that cost.

We used six paired seeds and the same size landing network. To pass, a pilot needed an average reward of at least 200 on each of two sets of 16 starts. We tested on 50 different starts afterward. The [earlier study](../) required consecutive checkpoints and used 12 seeds. Here a ready pilot can pass immediately.

## What survived a different flying game?

We took previously **fully trained** landers, taught them [Drift Relay](../../relay/) and then asked them to land again. This part started from the original full training runs, so it measures retention after extensive practice.

- **Keep two pilots.** All six passed on return without training. They landed 96.7% of the time and completed 95.7% of flight courses. Together their weights took 20,396 bytes.
- **Rehearse both tasks in one network.** All six also passed immediately. They landed 94.3% of the time and completed 96.3% of courses. The network used 20,500 bytes. Here integration saved no weight space because the separate flight pilot was only 412 bytes. Both approaches use a task label.
- **Practice flight alone in the shared network.** Landing fell to zero. Even after 491,520 new landing actions per pilot, none passed. Landing reached just 15.3%, and flight completion fell to 0.85%.

Extra practice had a cost even for the joint pilot. Eight more PPO updates left landing at 94.3% but reduced flight completion from 96.3% to 94.6%. Another round of offline rehearsal brought flight back to 96.3%.

## Could a forgotten pilot recover from notes?

We went back to the flight-only pilot before its attempted retraining. We reconstructed **256 examples** from the archived landing pilot, the notes we could have saved earlier. Each example contains a synthetic observation and the pilot's four action scores. Together they take 6,144 bytes. This tests how much information would have been enough to save. The agent did not choose these examples itself.

During “sleep” the network practiced matching those answers while keeping its flight behavior. After 512 offline updates, all six passed. After 3,072 updates they landed on **96.0%** of starts and completed **96.0%** of courses. This took 0.43 seconds of training, plus 2.84 seconds of one-time setup and 0.03 seconds to make the notes. The simulator was used only for scoring. The final network can run without the notes.

We repeated recovery on the RTX 5090 with only the saved flight-only weights and notes as learned inputs. All six sets of weights matched exactly at both checkpoints.

From the [RL folder](../../#quick-start) with CUDA-enabled PyTorch, run the comparison with one low-priority Box2D process.

```sh
nice -n 15 python run.py revisit --device cuda
```
