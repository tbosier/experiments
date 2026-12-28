# What should an agent remember after it sleeps?

[Full results and uncertainty](REPORT.md) · [Learning curves](sleep.png) · [Two runnable agents](../src/sleep_agent.py) · [Earlier curriculum study](../curricula/DESIGN.md)

[Follow-up experiment with Astra, the Martin compiler and an interactive policy explorer](../compiler/DESIGN.md)

A useful test for intuition is to disconnect external memory and ask fresh questions. A useful test for an exception is to give the network two situations with the same visible cues and change only which specific place it can recall.

I ran both tests on an RTX 5090. The first uses our previous reinforcement learning agents. The second is an independent simulation where we can control which events recur. “Sleep” means a scheduled offline update with no new environment interactions. Neither experiment models human sleep.

![Accuracy without lookup and effect of exact memory capacity](sleep.png)

## Try a saved memory

The two exported agents run on CPU using only NumPy and Safetensors. Run these commands from the reinforcement-learning folder.

```sh
python src/sleep_agent.py warehouse 25
python src/sleep_agent.py warehouse 25 --location 533
python src/sleep_agent.py logic implies 2 1793 3 2741 2 3717 3 561 2 480 3 3287 2 882 3 1383
```

The [warehouse agent](warehouse_agent.safetensors) from world 0 says **go** on sensor pattern 25. At location 533 its network still says go, and its saved exception changes the decision to **pause**. The network has no channel for location identity. The exported file contains its neural weights and eight location/action pairs.

The [logic agent](logic_agent.safetensors) from the first confirmation seed picks the first option. Each option gives two pairs of integers, a [predicate ID](../curricula/DESIGN.md#the-six-lessons) and a 12-bit input for each clause. The operations are `both`, `either`, `exclusive` and `implies`. The file contains only neural weights. Neither program needs the past rewards, a truth table, the other agents, or a memory manager.

## Can a remembered lesson become a neural response?

I restored the 128 final neural controllers from four consecutive lessons in [the earlier study](../curricula/DESIGN.md). Their previous training had overwritten part of their performance on earlier tasks. Each controller sees the operation and the two binary outputs of a frozen network that reads the clauses. The four operations and four possible input pairs give 16 cases.

An independently trained tabular bandit had recorded the successes and visits of its chosen actions in those cases. It saw the same stream of menus and exploration draws, though its greedy actions could differ. The sleep phase used the 16 empirical mean rewards from this separate teacher. It did not ask the simulator for answers. Starting from the last neural controller, Adam minimized squared error to those rewards with 16 examples per update. I compared replay by visitation count, a balanced sweep of the 16 cases, and replay weighted by current absolute error plus 0.025.

On the 64 confirmation agents, balanced replay took four-choice accuracy from **69.69% to 92.23% in 16 updates**, reaching **93.49% after 256**. The final policy answered within one correct response of the table across 65,536 questions. The evaluation used new draws of reserved inputs and predicate pairings. The confirmation split comes from the earlier study. This is a follow-up on that split.

After 64 updates all 64 controllers correctly classified all 16 cases at a threshold of 0.5. In particular, exchanging the two bits preserved AND, OR and XOR. It changed the answer for implication when the bits differed. The clause reader can still make errors. All 16 cases had teacher observations, so storing this finite mapping in weights is a sufficient explanation. General mathematical commutativity remains untested. The original 64-byte table is also smaller than the 401-parameter controller. The result establishes independence from lookup, with no claim of a speed or storage advantage.

This is related to [policy distillation](https://arxiv.org/abs/1511.06295), which transfers policy behavior into another network. The error-based replay comparison borrows the idea of giving experiences unequal priority from [prioritized experience replay](https://arxiv.org/abs/1511.05952). Our targets are empirical bandit returns, and the error sampler is a simple heuristic.

## Can the agent decide what deserves its own memory?

The second experiment gives the agent an existing routine, a day's log and two learned forecasts. It tries to predict two different quantities from what happened.

1. **Would the same response help somewhere else?** A small network predicts the cost of going minus the cost of pausing per future visit at other locations with the same eight sensor bits. It sees counts of outcomes, the number of distinct sites and how often the sites agree. Where observations support the predicted action, the agent practices it in proportion to the absolute predicted benefit, clipped to 20. Contradicted or unsupported actions receive zero weight.
2. **Would a specific location still benefit from an exception?** A second network predicts the total cost difference on future visits to that exact location, including zero if it never recurs. It sees that location's outcome counts and fractions. After replay, the agent keeps up to eight supported overrides with the largest predicted improvement over the neural action. A retained location absent today carries half its previous score. Other records expire. One incident can contribute to a general lesson and still justify an exception.

I specified the two kinds of prediction, the features, the support checks, the nightly schedule, and the capacity. The models learned the forecasts from 128 development worlds, using the following day as the target. Their weights froze before the 128 independent evaluation worlds. The transfer target excludes sites visited on the current day. Neither forecast sees the true category of a warning or the numeric location ID.

These are supervised predictions from synthetic logs with complete outcome feedback. The action cannot affect tomorrow's visits. During evaluation, the two learners only get the current day's outcomes before their update. They have no access to the next day's outcomes. An agent making decisions that change future events would need a separate experiment. Here the same events can be replayed under every policy, keeping the comparison paired.

### The test environment

- A location has an eight-bit observation with the meanings of the bits permuted and flipped independently per world. The ordinary rule needs two particular flags. An uncommon warning needs five other flags and applies outside the ordinary rule. Of 256 patterns, 64 are excluded from all visits and training, including one of the six warning patterns. A separate probe tests those excluded patterns.
- Each world has 384 recurring locations and 768 fresh single-use locations per day. Twelve random recurring locations with otherwise quiet patterns always require a pause. The remaining quiet visits have a 1% chance of an unpredictable transient incident. The hidden categories are used for evaluation. A missed high-cost pause costs 20, a missed ordinary pause or unnecessary pause costs 1, and a correct decision costs 0.
- Every arm in a world starts with the same 8 → 24 → 16 → 1 network trained on the ordinary rule for 80 updates on the allowed patterns without incidents. The neural policy sees the eight bits. Only exact recall can use the location's identity. That constraint makes location-specific information valuable by design.
- Each of six nights uses 40 full-batch Adam steps for the updating arms. Replay weights use visit counts, realized costs, one vote per distinct site, or the learned transfer forecast. Exact recall can prioritize visit count, cost per visit, total cost difference, or learned benefit. An unlimited comparator accumulates the observed cost difference for every site and follows its sign, falling back to the network on ties. Memory limits count persistent exact records. Neural weights, optimizer state, the current log and evaluation archives are separate.
- The primary comparison used eight slots. The later capacity sweep reused the same neural decisions, recomputed retention independently for each budget and compared next-day costs. It changes how much can be kept. The unlimited comparator also changes the rule used to act on a memory.

### What the agent kept

On average **7.63 of eight entries** were persistent exceptions. The learned network alone detected 1.92% of visits to those exceptions. Adding those entries raised detection to **83.56%**, while affecting 1.74% of all decisions. Recognizing a warning at a new location was easier than recognizing a never-observed warning combination, with respective hit rates of **99.94% and 71.48%**.

The eight-slot combination reduced cost per 1,000 decisions from 540.01 for learned replay alone to **206.47**. Uniform replay with a simple total-cost selector achieved **209.42**. The paired interval for savings over that simple baseline included zero. Weighting every costly incident heavily during replay gave the best detection on unseen warning patterns, 87.11%, but also raised false alarms on clear visits to 17.66%, versus 0.66% for the learned pair.

With 32 slots the cost fell to **149.16**, close to **148.39** with 128 slots. The cost rule for every location scored **168.87**. The plateau is specific to the number of exceptions, the noise rate and this simulator. The results support combining general learning and specific recall here. They give little reason to prefer a complicated selector on cost alone.

[Back to the question and run commands](README.md) · [Environment setup](../README.md)
