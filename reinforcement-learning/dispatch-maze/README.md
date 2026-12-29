# Does an old memory skill make a harder game cheaper to learn?

A courier gets four notes matching customers to docks. It has to find a pickup, bring the parcel through two walls to the right dock, and repeat that three more times before the deadline. The walls have one opening each. Customers, openings, pickups, docks and the start change between trips. The shortest solution averages 63.5 moves.

I gave PPO the four-note Transformer from [Delayed recall](../delayed-recall/), added a fresh driving policy, and compared it with the **same network initialized from scratch**. The old game had taught the reader to answer a customer query. It had never had to steer through these rooms.

**The old reader cut the new practice by 30% and still saved 17% of training time after paying for its original lesson.** These are averages over 16 fresh pairs, training one agent at a time on an RTX 5090 with validation included.

| Start | Dispatch updates | Dispatch actions | Dispatch time | Time with lesson | Passed |
|---|---:|---:|---:|---:|---:|
| Scratch | 419 | 3,432,448 | 1.687 s | 1.687 s | 12/16 |
| Trained reader | 293 | 2,400,256 | 1.186 s | 1.399 s | 14/16 |

An agent passes after scoring at least 90% twice in a row on 1,024 validation maps. Unsuccessful agents are charged all 512 updates. In the 11 pairs where both passed, the averages including prior training were 1.54 s from scratch and 1.27 s with the reader. The reader won on total time in 9 of all 16 pairs. The mean saving was 0.287 s with a paired 95% bootstrap interval of 0.060 to 0.510 s.

These timings start after compilation. Compiling the game took 39 s and the reader lesson took another 29 s in the single-agent run. A single cold run therefore favored scratch. Both deployed agents contain **32,714 parameters each**, or **130,856 bytes** of FP32 weights. The old skill occupies part of that capacity.

[Download the offline replay](https://github.com/tbosier/experiments/releases/download/rl-dispatch-v1/explorer.html) · [See the measurements](REPORT.md) · [Reproduce the study](REPRODUCE.md)

![Validation learning curves with and without a pretrained reader](comparison.svg)

## Which old skills helped?

The original [multi-condition experiment](PLAN.md) used a different set of 16 paired seeds. Each agent ran to the full budget. This let us compare equal amounts of practice as well as the cost to reach the target.

- **Reading transferred.** The agent with the trained reader passed in 15 of 16 runs, against 10 from scratch. At the full budget, average success on 4,096 unseen layouts was 96.83% versus 93.63%. That final score difference was less certain than the difference in learning speed.
- **Reading survived.** The reader still got 99.46% on the old lookup test, down from 99.61%. Freezing it kept that score intact and yielded 96.99% dispatch success. We saw no clear advantage to updating it.
- **Driving practice could get in the way.** Combining the reader with a policy for driving straight to a visible destination solved 98.49% of simpler four-drop trips before any new practice. Add pickups and that fell to 0.05%. Bringing both skills into the harder game cost 3.57 million actions including lessons, versus 3.54 million from scratch and 2.64 million with the reader alone. We did not isolate the cause.
- **Removing progress feedback made the gap more visible.** When the agent earned rewards only at stops, 15 of 16 reader runs passed and 7 of 16 scratch runs passed. Halfway through training the validation scores were 84.03% and 35.88%.

The reader interprets the same customer and dock symbols in both games. I chose the skill and wired its output into a navigator that sees explicit geometry. This tests reuse of a known, compatible skill. Automatic skill selection, vision and transfer across unfamiliar interfaces remain open questions.
