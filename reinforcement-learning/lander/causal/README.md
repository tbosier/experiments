# Does learning what the engines do make a better LunarLander pilot?

**Taking control lessons saved time. Adding an explicit estimate of the engine effects showed no clear extra speedup.** I trained two small policies on simplified physics. One practiced braking sideways and staying upright. The other managed descent and slowed down near the ground. I joined their weights into one pilot and tested it on Gymnasium LunarLander-v3.

![Training time and landing success without adaptation](comparison.svg)

## How much faster?

Each row averages six matched training seeds. Times include both lessons where applicable. We stopped at the first validation pass or 120 landing updates. Scratch PPO passed in five runs. All other methods passed in six.

| Method | Lesson updates | Landing updates | Total actions | Warm training | Speed vs scratch | Test landings |
|---|---:|---:|---:|---:|---:|---:|
| PPO from scratch | 0 | 68.00 | 278,528 | 28.18 s | 1.00× | 94.7% |
| PPO with engine effects from scratch | 0 | 66.67 | 273,067 | 24.15 s | 1.17× | 88.0% |
| PPO throughout | 48 | 2.67 | 109,227 | 2.28 s | 12.38× | 91.0% |
| PPO with engine effects throughout | 48 | 4.00 | 114,688 | 2.96 s | 9.51× | 82.0% |

A lesson update costs 2,048 simulated actions. A landing update costs 4,096 real game actions. The simplified GPU lessons also run much faster per action than Box2D. The **60.8% saving in total actions** with ordinary pretraining offers a more portable comparison than the clock speedup. The benchmark reused six scratch PPO runs from an earlier session on the same RTX 5090. The original planner call, GPU setup, validation and testing are separate costs in the [full report](REPORT.md).

How much did the one capped scratch run matter? On the five seeds where every method passed, ordinary pretraining still saved 52.8% of all actions and ran 9.39× faster than scratch PPO. The apparent advantage for estimated effects from scratch reversed on this subset. That comparison is sensitive to which seeds we include.

## What did the causal estimator contribute?

The pilot already samples random actions according to its current policy. We use those known probabilities to estimate how each engine changes velocity and spin compared with coasting. We fit the effects on half the simulation lanes and use them to adjust learning on the other half, then swap halves. After one LunarLander update the two side engines showed opposite effects on rotation. The main engine primarily changed vertical speed. Each deployed pilot uses the same **19,984 bytes of weights**. Only the neural policy transfers between stages. The effect estimates are fitted again during training.

- **Learning controls.** Both learners reached the throttle benchmark in one update. Steering averaged 3.83 updates for ordinary PPO and 3.50 with effects. The small gap came from a single pair. Estimating effects took longer for both skills.
- **Learning the full game.** We tried both algorithms after each curriculum. In both cases ordinary PPO averaged 2.67 further updates and the adjusted version averaged 4.00. Four pilots out of six for each curriculum passed immediately, leaving little room for further savings. We checked every eight updates.
- **Trying the game without practice.** On 16 new pairs after half the lessons, the adjusted pilots landed 65.6% of the time versus 58.4% for ordinary pilots. The paired 95% interval for the difference covered −11.6 to +28.0 percentage points. Six pairs improved, six did worse and four tied. Estimating effects cost about 22% more training time at this budget.

This tests one way of using randomized controls in PPO, in one game with highly relevant lessons. The data leave room for either an advantage or a disadvantage from the adjustment. Each final landing rate measures performance at that method’s stopping point. Training budgets differ.

[Full results](REPORT.md) · [Reproduce](REPRODUCE.md) · [Main plan](PLAN.md) · [Follow-up plan](HOLDOUT.md) · [Saved models and scores](results/) · [Original scratch pilots](../return/)
