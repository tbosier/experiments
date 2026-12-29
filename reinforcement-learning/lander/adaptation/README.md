# Can a pilot cope on the first flight in a new world?

**A pilot that practiced three changes to gravity and wind landed 89.6% of its first flights with a weaker main engine.** A pilot with only normal training landed 62.0%. A beginner landed none. Every one of the six matched pilots improved with the extra practice. The average gain was 27.6 percentage points, with a paired bootstrap interval from 21.9 to 32.3.

This was transfer to one specific surprise. Hard gusts were still a problem. On first encountering strong gravity and wind together, the sequential pilots landed just 19.3%.

[Download the interactive results and flight replays](https://github.com/tbosier/experiments/releases/download/rl-lander-adaptation-v1/explorer.html) · [See every comparison](REPORT.md) · [Reproduce](REPRODUCE.md) · [Download the standalone study](https://github.com/tbosier/experiments/releases/download/rl-lander-adaptation-v1/lander-adaptation.zip)

![Immediate landing success and warm training time by method](comparison.svg)

## Which approach was fastest?

The pilot took [steering and throttle lessons](../causal/) and learned ordinary LunarLander. It then practiced three conditions, in order. First we changed gravity from −10 to −11.75. Then we restored normal gravity and turned on wind and turbulence. Third we combined them. Each visit took eight PPO updates. Finally we turned off the wind, restored normal gravity and cut main thrust by 18%. We measured how well it could fly immediately and how much further training it took to land at least 16 times in 20 validation attempts.

- **Most capable on arrival.** Sequential PPO needed 8.67 more updates or 1.73 seconds on average. Scratch PPO spent 69.33 updates or 13.89 seconds. The sequence used 87.5% fewer new interactions. The ratio of average new training times was 8.04×. Three pilots qualified with zero new updates.
- **Cheapest total training in this comparison.** Ordinary home training followed by engine-effect PPO took 20.67 new updates and 4.20 seconds. Including earlier practice brought it to 6.48 seconds, about 2.14× as fast as scratch. It started at the original 62.0% success rate. Engine-effect PPO estimates what each randomized control changes and uses those estimates during learning.
- **Counting everything learned before the switch.** The sequence cost 9.05 seconds in total, 1.53× as fast as scratch, including both lessons, home training and all three changes. That is slightly more time than going straight from ordinary home practice to ordinary PPO on the new engine, which took 8.67 seconds. The sequence's main benefit was better flying from the beginning.

All six transfer pilots per method qualified. Four out of six plain scratch pilots did. The two misses count as 96 updates each. Among the four pairs where scratch passed, sequential pilots averaged seven new updates versus 56 from scratch. We used the same warm RTX 5090. Fresh runs use a faster CUDA implementation than the saved home runs. Setup, the original curriculum design, evaluation and file writes are separate. [See timings and actions by seed](trials.csv).

## Could extra practice alone explain the improvement?

With the same six pilots and fresh starts, we compared **24 additional PPO updates** in different conditions. On the weak main engine, the gravity → wind → both sequence landed 78.6% immediately. Repeating normal flight reached 65.6%, reversing the sequence reached 63.0% and interleaving the worlds reached 62.5%. The gap between the original sequence and equal home practice was +13.0 points, with a paired interval from +6.8 to +20.8. On weaker side jets, extra home practice did just as well. [Order test](ORDER.md)

We also let the GPU imagine flights in a simple physics model. Searching for an input adjustment took about 0.55 seconds and 5.64 million simulated actions. We folded the result into the same policy. On another set of starts, weak-engine success rose from 54.7% to 83.3% after varied practice, but home success dropped from 92.2% to 72.4%. The inexpensive simulation was useful for some changes and costly for others. [Imagined flights](DREAMS.md)

## Did the pilot remember?

After practicing the weak engine for eight updates, the sequential PPO pilot still landed **95.8%** at home. The original home pilot landed 93.2% on the same starts. Across all four earlier conditions, sequential PPO averaged 66.1%. The sleep version averaged 58.1%. Here sleep meant two rounds per world of offline imitation of decisions recorded from earlier and current policies. The ordinary sequence already retained its home skill. Replaying earlier decisions could also preserve a response that needs to change.

A single pilot uses **19,984 bytes** of FP32 weights. Sleep adds 6,144 bytes of notes per world during continued training. The notes can be dropped at deployment. Keeping four callable pilots takes 79,936 bytes. Having the correct pilot supplied for each old world delivered 58.9%. Later practice sometimes improved on earlier policies.

## Can it work out a change during the first flight?

The pilot kept nine numbers from ordinary practice. Each engine has a signature describing its effect on horizontal speed, vertical speed and rotation. Given four moves, it could coast once, try the three buttons and work out their new meanings. We supplied the matching algorithm and told it that coast was fixed. Its predictions used the motion it observed.

In high gravity and wind it correctly matched every shuffled layout on 36 distinct starts. The six pilots landed 25.0% of flights after remapping, versus 7.4% after making the same four moves without remapping. Knowing the controls in advance gave 29.6%. Recognizing a change is only part of the challenge.

We then froze the decision rule, pilot and 36-byte table. We shuffled the buttons again on new starts with a weaker main engine and calm weather. **Identical probes with no remapping gave 13.9% success. Remapping gave 81.9%, against 82.9% with perfect information.** This took zero new training steps. The four actions still cost time, impulse and reward within each episode. [See the follow-up](COMBINATION.md).

The [interactive comparison](https://github.com/tbosier/experiments/releases/download/rl-lander-adaptation-v1/explorer.html) opens on one successful correction. It includes all the high-gravity wiring flights. [The report](REPORT.md) also covers the second wiring test, the extra-practice and order controls, a braking-distance rule, and a GPU simulator for imagined practice.

## What this establishes

The results concern this implementation, these six training seeds and this family of tasks. We supplied the curricula, observations, action interface, sleep schedules and within-flight rules. All reported landings took place in the actual Gymnasium LunarLander-v3 task with the stated modifications. The pilots have no access to the altered simulator settings. The experiments measure success in the game.

[Main protocol](PLAN.md) · [Memory comparisons](MEMORY.md) · [Inference rules](PROBES.md) · [Extra practice](ORDER.md) · [Simulated practice](DREAMS.md) · [Combined change](COMBINATION.md)
