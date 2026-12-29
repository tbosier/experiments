# Can an agent get a head start on a game it has never played?

**The students who practiced 24 different drills won 87.35% of new games on their first test.** The students who spent just as long repeating six drills won 12.24%. A fresh network won 1.11%.

![How much practice does the next game need?](learning.svg)

[Download the interactive results](https://github.com/tbosier/experiments/releases/download/rl-growth-v1/explorer.html) or open [explorer.html](explorer.html) locally. Try **Locked delivery** and move the slider. Switch between seed 701 and seed 705 to see the failure hidden by the average.

## What counts as a new game?

In one exercise the agent finds a key and opens a door. In another it collects a box and puts it in a bin. In **Locked delivery** it has to do both. There is one pocket. Opening a door leaves the key in the pocket, so the agent also has to put the key down.

The agent sees a local tile view and its last action and reward. It receives no inventory display, game label, teacher moves or intermediate rewards. We used one small recurrent PPO network with **178,780 bytes** of FP32 weights including the value head. The same network size applies to every row. All of the new games reuse familiar symbols and rules. These are 24 related exercises across six types of behavior in one custom grid world.

We trained six students using different seeds and lesson orders. Five passed all 24 drills on held-out layouts. Seed 705 passed 19. We kept it in the results. It missed several exercises involving a full pocket, then accounted for both failures in the 24-drill group. That is a useful lead for a follow-up, with only one such student here.

## How much training did it save?

We took independent copies of the same student at different points in its education. Each copy learned one of nine new combinations. The last column charges for the lessons once and then the nine adaptations.

| Starting point | Passes | Practice per new game | Time per game | Total for nine including lessons |
|---|---:|---:|---:|---:|
| Scratch | 17/54 | 1,140,812 actions | 2.21 s | 19.90 s |
| 6 drills | 37/54 | 740,314 | 1.41 s | 15.75 s |
| 12 drills | 47/54 | 458,752 | 0.88 s | 14.05 s |
| 18 drills | 53/54 | 223,308 | 0.43 s | 13.09 s |
| 24 drills | 52/54 | 206,317 | 0.40 s | 15.86 s |
| 6 repeated | 33/54 | 893,231 | 1.70 s | 27.57 s |

**For one game the preparation was expensive.** The 24 drills alone took 12.29 seconds and 6,291,456 actions. Over nine games, the 18-drill checkpoint gave the lowest total cost, saving about 34% of training actions compared with scratch. Adding the last six drills improved first attempts on average. The difference in success over the whole learning curve was small and uncertain.

The clock measures synchronized training on an RTX 5090 with three students in parallel. A pass needs at least 80% success at two consecutive checks. Each check is 16 PPO updates apart. We charged the second check or the entire 160-update limit on failure. These are capped costs. Many scratch agents never passed. Everyone continued to the limit for the final comparison. The full study ran 632 million training actions in about 6 minutes 44 seconds of training, excluding setup, tests and file I/O.

## What if one agent keeps playing?

We also passed the same weights from one game to the next. When games came in increasing order of required interactions, the final student averaged **91.08%** across the nine games. With difficulty groups rotated through all six orders it averaged **84.63%**. Each figure averages six final networks, one per seed.

**There was no clear trend toward cheaper learning as games accumulated.** In the balanced sequence the last three games cost 24.9 updates on average. Starting those exact games again from the original 24-drill checkpoint cost 18.7. The continuing students' score on the original drills fell from 96.96% to 80.74%. Reusing a good starting model helped. Continuing to specialize could wear away that advantage.

## How much of the past mattered?

In a separate test, we rebuilt the students' recurrent state from a shorter history on every move. Before practicing **Locked parcel**, they won 0.46% with just the current observation, 72.59% with the last eight observations, and 74.02% with the full episode. Across all nine games, eight observations gave 87.18% and the full history gave 87.35%.

This tells us about reliance on recent events in these particular trained networks. An architecture comparison would need to train a Transformer too. A useful stress test would put a long gap between seeing a clue and using it.

[Full results and uncertainty](REPORT.md) · [Analysis plan](PLAN.md) · [Reproduction guide](REPRODUCE.md) · [Policies and optimizer states](https://github.com/tbosier/experiments/releases/tag/rl-growth-v1)
