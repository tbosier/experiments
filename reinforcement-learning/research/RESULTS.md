# What does earlier experience buy?

[Try the 576-entry leaderboard](https://github.com/tbosier/experiments/releases/download/rl-transfer-lab-v1/tournament.html) · [Browse the scores](driving/gates/REPORT.md) · [Get the release](https://github.com/tbosier/experiments/releases/tag/rl-transfer-lab-v1)

A driver with years of practice would have a head start in a different city. How do we tell whether an agent has learned something equally reusable? We measured success before new practice, the additional work to pass a test, and the bill including the initial lessons. The answers differed across tasks.

## What we observed

| Experiment | What transferred | What limited the result |
|---|---|---|
| [Stretch reaching](stretch/) | A near-target lesson helped with farther targets and reduced movement limits. The prior reached 63.93% of goals immediately. It took 3.33 new PPO updates versus 28 from scratch. Including the lesson, total training fell from 11.98 to 5.03 seconds. | Success at first qualification was 93.36% versus 98.57% for fresh PPO. A hand-coded controller passed every target. The task uses exact distances and only two movement axes. |
| [Walking after an unexpected failure](../quadruped/unscheduled/) | A learned detector chose which way to use a saved policy, with no alarm supplied. An unexpected right knee failure gave 88.90% walking success against 7.16% unchanged. | A deliberate pulse filtered false alarms but cost time. The mirror transform and labeled training faults were supplied. |
| [Update search](driving/) | On two reward schedules the Mac found an update that gets smaller with the number of visits. On familiar steering it took fewer iterations to relearn. | A tuned decreasing step size matched the discovered rule exactly. On reversed controls, experience could slow learning. |
| [Architecture tournament](driving/gates/) | Four of 576 designs passed 11 gates. One represented each state by a vector direction. It scored 88.42% on unfamiliar roads before any new updates. | Target-only training on the same total budget was competitive. With reversed steering the same design initially managed about 35% in follow-up tests. |
| [Deciding when to check](transfer/) | Pretrained PPO used 21.68% extra releases versus 31.53% for fresh PPO. Its new practice took 0.36 versus 12.46 milliseconds. | Adding the lesson raised the cost to 17.37 milliseconds. A decision rule based on whether a check could change the action gave higher utility. |
| [Linked memories](memory/) | Learned attention with the right relationship and normalized directions reached 95.06% after key magnitudes changed. Unrestricted dot-product attention scored 63.68%. | A fixed two-link cosine lookup did better. None could know about an unobserved replacement. |
| [Overnight calibration](memory/REPORT.md) | After twelve related sites a four-number predictor reached 96.88% on unseen devices sharing the rule. Retaining about two local exceptions covered all return visits. | The original calibration suffered. Keeping both predictors and paying for a measurement when they disagreed reached 98.96% in a separate mixed test. |

## Where causal reasoning fits

There are two distinct ways to ask what an action causes. During **training**, branch the simulator from the same state and change just the action. At **deployment**, take an action to find out which dynamics apply. The first requires a trustworthy simulator. The second takes time and can interfere with the task.

The spherical driver left the road on 1.79% of ticks after conventional training and 1.08% after paired alternatives. Resampling the alternative outcomes independently gave 1.32%. This suggests testing both improved action coverage and shared disturbances. Neither explains every result. The walking detector usually had enough information in ordinary movement. The dispenser benefited most from asking whether the answer could change the decision.

A sensible next experiment is to let the robot choose among ordinary feedback, a diagnostic action and a stored policy using predicted error costs. Begin with a change that is sometimes observable without acting. Reserve a whole class of changes for the final test and include deliberately obsolete memories. The [next-batch plan](driving/gates/PLAN.md) describes promotion rules.

## What these tests can establish

These are separate simulations of mechanisms. We have not assembled a robot that can navigate a kitchen, grasp a cup, fill it, walk and hand it over. We also have no general law showing that each new task gets cheaper. The [original protocol](PROTOCOL.md) includes larger comparisons that remain open. The lab screens methods cheaply first.

The MacBook ran the steering search and bounded tournament. The RTX 5090 ran the neural and physics experiments. Timings from those machines are not interchangeable. Training clocks exclude evaluation unless marked. Declaration of an initial budget, follow-up changes, raw records and clocks appear beside each experiment. The arithmetic search, gates and hand-specified architectures are exploratory. No claim of inventing a new RL algorithm follows from winning the tournament.

## Verify

From this directory, run `bash verify.sh` in a Python 3.12 environment with NumPy 2.5.4. It regenerates the reports and tables into a fresh temporary directory and checks them against this snapshot. GPU dependencies are needed for retraining. The search and gated runs need a C++17 compiler. Each study gives its own reproduction commands.
