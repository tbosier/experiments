# When should an agent let go of a key?

An agent has one pocket. To collect an object in the next room it needs to pick up a key, open a door and **put the key down**. Using the key leaves it in the pocket. The agent sees a local view with no inventory display. It earns its first reward in the combined game when it collects the object.

**Practicing with an occupied pocket helped the agent learn the whole problem sooner.** We saw almost the same advantage in two separate sets of training runs, including a follow-up with new layouts and an extra control.

![Learning curves on two sets of agents and maps](learning.svg)

[Download the offline replay viewer](https://github.com/tbosier/experiments/releases/download/rl-unlock-v1/explorer.html) or open [explorer.html](explorer.html) from a local checkout. Choose **Door open** to see two copies of the same pilot, one with its short-term memory cleared on every move. Seed 301, map 1 is a good place to start.

## The experiment

We used [XLand-MiniGrid's UnlockPickUp](https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/src/xminigrid/envs/minigrid/unlockpickup.py) and recurrent PPO. There is one trainable neural network per student. No teacher answers, progress flags or instructions about which skill to use enter the online comparison.

Both prepared groups practiced unlocking a door and picking up an object in a separate room. In **Full hand**, we replaced half of the pickup practice with the same drill starting with a different object already in the pocket. There are no keys or doors in that exercise. Both groups spent exactly 1,048,576 actions on lessons. Neither got to practice the combined game during preparation.

### Results on 12 new training seeds

| Training | Passed | Mean PPO updates charged | Mean actions including lessons | Training time | Final test success |
|---|---:|---:|---:|---:|---:|
| From scratch | 0/12 | 512 | 4,194,304 | 8.03 s | 0.07% |
| Scratch with the same optimizer restart | 0/12 | 512 | 4,194,304 | 8.15 s | 0.42% |
| Empty hand | 7/12 | 413.3 | 3,386,027 | 6.55 s | 58.50% |
| Full hand | 9/12 | 304 | 2,490,368 | 4.82 s | 74.98% |

Passing required 80% success on two consecutive checks. Every failure counts as the entire 512-update budget. These capped costs give a **26% saving overall** for Full hand compared with Empty hand. Looking only at practice on the combined game, the saving was **38%**. Nobody in the scratch groups passed, so we cannot calculate a time-to-pass ratio against scratch. The clock measures training on an RTX 5090 with three students side by side. It excludes compilation, testing and saves. All groups continued to 512 updates for the final test.

Our main measure was average success throughout practice on the combined game. Full hand beat Empty hand by **30.8 percentage points** in the initial six pairs and **31.1 points** in the new 12 pairs (95% paired bootstrap interval +4.9 to +54.8). The treatment helped in ten of the new pairs, hurt one and tied one. The interval for the final score difference includes zero. The evidence for learning earlier is stronger than the evidence for a better endpoint.

This was a demanding sparse-reward test for this PPO configuration. Longer training or better-tuned exploration could change the scratch result. The maps vary within a fixed two-room geometry. The result leaves open how far the learned behavior transfers to different games.

## A closer look at memory

**During a game.** The 12 new Full hand pilots averaged 75.0% success. Clearing their recurrent state every move left 6.0%. Hiding the previous action as well left 1.0%. This exploratory intervention shows reliance on recent history. It cannot identify what the model encoded. In 54.7% of successful episodes the pilot attempted a pickup after opening the door while still carrying the key. Trying an action and reacting to the outcome can work here.

**Between games.** In the initial six pairs, resetting only the last action layer at the switch hurt learning on average. It reached the threshold on four of six runs, versus five for the intact Full hand pilot. The [earlier LunarLander result](../lander/selection/) gave us a reason to try this, but it did not generalize here. Training on everything jointly reached the threshold in three of six runs.

**During sleep.** We saved teacher answers and the sequence of observations and previous moves leading up to each answer. During offline practice, a returning student and a fresh network received identical examples. Here are the results on the initial six Full hand pilots.

| Student | Stored decisions | Example bytes | Prior lessons | Combined game |
|---|---:|---:|---:|---:|
| After target training, before sleep | 0 | 0 | 84.7% | 83.3% |
| Returning, 512 offline updates | 256 | 15,872 | 94.4% | 83.3% |
| Fresh, 512 offline updates | 256 | 15,872 | 90.3% | 44.3% |
| Fresh, 512 offline updates | 8,192 | 507,904 | 94.3% | 80.9% |

The whole retention gain with 256 examples came from **one student, seed 305**. Its old lesson score recovered from 8.1% to 66.7%. It still failed the combined game. The other five retained 100% on the old lessons without sleep. The experienced students already knew the combined task, so their advantage here cannot distinguish retention from faster relearning.

The actor and critic together use **178,780 bytes** of FP32 weights. The examples can be discarded after rehearsal. Storing 8,192 decisions takes substantially more space than saving the model. Training also uses optimizer state and working memory.

[Full report](REPORT.md) · [Plan](PLAN.md) · [Additional comparisons](FOLLOWUP.md) · [Reproduction and weights](REPRODUCE.md) · [Per-seed trials](trials.csv) · [Learning curves](curve.csv) · [Sleep](sleep.csv) · [Source of the simulator](https://github.com/dunnolab/xland-minigrid)
