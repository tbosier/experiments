# Can a pilot cope with a change on the first flight?

We distinguish acting immediately, identifying a change during a flight without weight updates, and improving with PPO. This is a small paired simulation study. A soft landing in the game is the success criterion. It does not measure real-world safety.

## Worlds and costs

Use the discrete Gymnasium LunarLander-v3 on seeds 41–46 from [the controls study](../causal/). Keep all six, including weak pilots. Use normal gravity magnitude 10 as home. Visit gravity 11.75, wind 15 with turbulence 1.5 at normal gravity, then both together. Hold out a fourth independent change, 82% main thrust at home gravity without wind. Also test a hidden change in the action wiring. Keep costs of earlier skills, real training, sleep, checks, and deployment memory separate.

In each world use common episode starts for all pilots and disjoint training, validation, final test and diagnostic starts. For each new flight reset every temporary estimate. Score successful terminations, failures, timeouts and mean reward. The primary endpoint is landing rate over 32 fresh starts per pilot before training on weak thrust. Secondary endpoints are the same rate after 8 updates, retention on prior worlds and time to a first competence check. For the check require at least 16 successful landings in 20 validation flights. Report independent test scores even if selection failed. This target differs from the previous two return checks.

## Comparisons

- Fresh PPO and the previous randomized engine-effect PPO start from the same random weights. Pretrained pilots start at the saved end of ordinary or engine-effect home training. Compare the two matching paths and cross the adaptation method on weak thrust. Include original lesson and home costs. Each new PPO update costs 4,096 actual Gym actions.
- On gravity, wind and both, measure short adaptation at 0, 4 and 8 updates. Compare scratch on each with experienced pilots visiting those worlds sequentially. Also compare direct transfer from home, sequential rehearsal and a single pilot practicing a mixture of the three worlds with equal online budget. Always train through 8 per stage even if already competent.
- Sleep means offline policy distillation on bounded reminders of earlier behavior, interleaved with new practice. Keep previous policies as an external library for comparison. Evaluate performance on old worlds after the sequence and after learning weak thrust.
- On weak thrust measure the same checkpoints and continue if needed to 12, 16, then every 8 through 96. Record the first passing checkpoint, or charge the cap on failure. Always keep an 8-update endpoint, using exactly the same budget for each pilot. Separate time charged through the first check from additional measurements. Compare paired differences over training seeds.
- For within-flight adaptation, try a short fixed sequence of controls and use its observed consequences to infer a hidden action permutation by matching remembered physical effects. Count every probe in the game. Compare with untouched policies, identical probes without remapping, and known wiring. Keep the test separate from selection. We supply the family of possible changes and the matching rule.

The protocol is exploratory. Changing the order, the physics, or the choice of reward versus a landing target may change the result. No planner call, GPU training only, one serial low-priority host driver for the required Box2D dynamics.
