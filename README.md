# Experiments

Small experiments about questions I keep coming back to. Each folder has the question, the result, what could explain it, and enough code and data to try it yourself.

## [Language-model compression](llm-compression/)

Can a model learn from a stream of text while keeping only small changes? I trained on WikiText-2, tested [how small the changes could get](llm-compression/REPORT.md) and compared [eight consecutive updates](llm-compression/chain/) to uninterrupted training. One rolling 2.44 MB update kept 89% of the improvement in test log loss on top of a 269 MB model.

Did that practice help the model [learn *War and Peace*](llm-compression/book/)? It reached a common prediction target five updates earlier with ordinary book training. Recompressing throughout the book never reached the target in 128 updates.

![Eight compressed changes to a language model](llm-compression/chain/comparison.png)

## [Reinforcement learning](reinforcement-learning/)

Why should an agent start over every time the world changes? [Our research plan](reinforcement-learning/research/) follows that question from a single dispenser button to a two-legged robot bringing someone water.

**[What if steering reverses mid-flight?](reinforcement-learning/research/controller/)** Three observations of the side jets raised LunarLander success from 0.23% to 41.16% on paired faults. The same rule can mistake a delay for a reversal. [See the five proposals and why candidates were cut](reinforcement-learning/research/controller/REVIEW.md).

**[Can experience travel?](reinforcement-learning/research/RESULTS.md)** We tested 576 simulated drivers, a robot reaching beyond its practice area, and a memory that connects devices to their parts. [See every gate](reinforcement-learning/research/driving/gates/) or [download the interactive results](https://github.com/tbosier/experiments/releases/download/rl-transfer-lab-v1/tournament.html).

**[Walking with a failed knee](reinforcement-learning/quadruped/)** tests how much earlier practice is worth. Across six new seeds a short lesson on varied ground brought total training from 4.87 s to 2.90 s. A separate two-command knee check let a left-knee specialist switch sides mid-stride. [Replay the same failure with and without using the response](https://github.com/tbosier/experiments/releases/download/rl-walking-v1/walk.html).

**[LunarLander in wind](reinforcement-learning/lander/reliability/)** compares six frozen pilots across 54,656 development and test flights. Accounting for drift and rotation improved landings in wind from 52.6% to 64.8%. [See the impacts, exits, timeouts and costs](reinforcement-learning/lander/reliability/REPORT.md).

In **[Adapting to new physics](reinforcement-learning/lander/adaptation/)** a pilot that practiced changing gravity and wind landed 89.6% of its first flights on a weaker engine. A home-trained pilot landed 62.0%. With three engine buttons shuffled, a 36-byte memory helped the pilot identify the controls in four actions. [Replay the flights](https://github.com/tbosier/experiments/releases/download/rl-lander-adaptation-v1/explorer.html).

In **[LunarLander control lessons](reinforcement-learning/lander/causal/)** a pilot practiced steering and throttle separately. Ordinary PPO took 2.28 s including practice, versus 28.18 s from scratch. Estimating what each engine caused during training took 2.96 s with the same lessons. [See all six comparisons and the follow-up](reinforcement-learning/lander/causal/REPORT.md).

In **[Inventory transfer](reinforcement-learning/inventory-transfer/)** a buying policy practiced on small networks before running 30 warehouses. It needed 23.25 new updates versus 56.25 from scratch. Counting the 32-update lesson brought the two paths close to a tie. [Explore the service and spending trade-off](https://github.com/tbosier/experiments/releases/download/rl-inventory-v1/explorer.html).

In **[Dispatch maze](reinforcement-learning/dispatch-maze/)** a courier learned to pick up and deliver four orders. A Transformer that already knew how to read customer notes saved 30% of new practice and 17% of warm training time including the reading lesson. [Replay both couriers side by side](https://github.com/tbosier/experiments/releases/download/rl-dispatch-v1/explorer.html).

In **[Delayed recall](reinforcement-learning/delayed-recall/)** a Transformer learned to recall customer codes after 100 other decisions with 97.65% accuracy. I gave it a four-byte notebook, then restarted it. What should it keep? [Change a code and inspect its saved notes](https://github.com/tbosier/experiments/releases/download/rl-recall-v1/explorer.html).

In **[Skill growth](reinforcement-learning/skill-growth/)** I gave an agent 24 exercises and tested it on nine new combinations. It won 87.35% before practicing those games. Repeating six exercises for the same budget gave 12.24%. After paying for the lessons, the 18-exercise checkpoint had the lowest total training cost. [Explore the learning curves](https://github.com/tbosier/experiments/releases/download/rl-growth-v1/explorer.html).

In **[UnlockPickup](reinforcement-learning/unlock-pickup/)** an agent must unlock a door, let go of the key and pick up an object. Practicing with an occupied pocket saved 26% of training actions compared with practicing only empty-handed pickup and unlocking. In 12 new runs, nine prepared agents passed. None of the agents trained from scratch passed within the same budget. [Watch the same agent with and without short-term memory](https://github.com/tbosier/experiments/releases/download/rl-unlock-v1/explorer.html).

In **[Artificial Childhood](reinforcement-learning/childhood/)**, a short curriculum and offline rehearsal took 15,050 actions across ten towns that arrived one at a time. Starting a new agent in each town took 106,396. The final shared policy succeeded on 98.26% of test trips. [The sleep experiment](reinforcement-learning/childhood/PRACTICE.md) measures how much practice survived after each night.

What if all ten towns are available from the beginning? [One 30 KB model trained on all ten together](reinforcement-learning/childhood/mixed/) reached 98.55% success in 0.344 seconds. A 302 KB version reached the initial target about twice as fast.

In [town eleven](reinforcement-learning/childhood/eleven/), the small network learned familiar rules about seven times faster than a fresh one. Reversing one rule made fine-tuning fail on every seed. A 40-byte table learned the exceptions in one update. We measured how long it took to absorb them into the original network.

I saved a LunarLander pilot, gave it a different flying problem, and let an LLM connect three old networks. The combination hit the target in about a fifth as many training moves as a fresh agent. Then a much simpler idea worked almost as well. The [flight experiment](reinforcement-learning/relay/) includes that control and the comparison after a full training budget.

![What the pilot learned and what it forgot](reinforcement-learning/relay/comparison.png)

| Question | What happened |
|---|---|
| [Does a second maze get easier?](reinforcement-learning/mazes/) | Navigation practice roughly halved the work when the goal stayed put. |
| [Which logic lessons transfer?](reinforcement-learning/curricula/) | Across 63 mixtures, a reusable reader helped most when the new task actually needed it. |
| [Can an agent put its notes away?](reinforcement-learning/sleep/) | Offline replay restored quiz accuracy. For a tiny table, lookup was cheaper. |
| [Can a compiler shrink a memory?](reinforcement-learning/compiler/) | Two bytes per agent plus shared rules preserved the earlier choices. Some useful information still disappeared. |
| [Can smaller lessons teach LunarLander?](reinforcement-learning/lander/) | The agents used 44% fewer training moves, counting both lessons. |
| [How fast can a pilot learn LunarLander again?](reinforcement-learning/lander/return/) | After forgetting how to land, all six pilots recovered from 6 KiB of examples without any new game experience. |
| [Could the same 256 examples teach a complete beginner?](reinforcement-learning/lander/selection/) | On the original six notebooks, a fresh network landed 94.7% of the time after 512 updates. Returning pilots landed 95.7%. |
| [Can a lander fly a new course and still land?](reinforcement-learning/relay/) | Replay kept both skills. A separate 412-byte pilot was competitive too. |
| [Can I freeze both pilots and just train the links?](reinforcement-learning/connections/) | That worked. A 512-byte update to the saved base still landed 95.58% of the time. |
| [How much time do transfer and sleep save?](reinforcement-learning/timing/) | Reuse reached a modest target sooner. Scratch was stronger at high precision. Sleep cost extra training time. |
| [Does task ten cost less than task two?](reinforcement-learning/lifetime/) | A four-update limit on reuse helped. An unlimited attempt could hold the agent back. |

[Try a short CPU run](reinforcement-learning/#quick-start) · [Browse the saved checkpoints](https://github.com/tbosier/experiments/releases/tag/rl-v1) · [MIT license](LICENSE)

## What would you try?

I’d be especially interested in a task where two old skills together beat either one alone. If you have an idea, another explanation, or a run that went differently, [start a discussion](https://github.com/tbosier/experiments/discussions). Bugs and reproduction trouble are welcome in [Issues](https://github.com/tbosier/experiments/issues).
