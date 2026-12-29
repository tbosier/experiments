# Could a pilot learn to land in pieces?

I split the controls into steering and throttle. A planner designed two simplified lessons. Each specialist learned with PPO, then the two networks became one trainable LunarLander-v3 actor.

**The curriculum used 150,187 training actions versus 270,336 from scratch**, counting both lessons. That’s 44.4% fewer over 12 paired seeds. The one-time planner call cost more wall time than it saved on a single run. Both approaches ended at similar scores.

We [retested the frozen pilots in wind](reliability/). Estimating the motion their commands failed to explain helped all six pilots in wind. With stronger gravity as well, the correction raised landings from 29.6% to 37.2%. [Inspect failure counts and paired comparisons](reliability/REPORT.md).

How well does a pilot [adapt when the physics change](adaptation/)? After practice in high gravity, wind and both, the ordinary PPO pilot landed 89.6% of the time on a new weak engine before further practice. [See the flights and training costs](https://github.com/tbosier/experiments/releases/download/rl-lander-adaptation-v1/explorer.html).

We also [estimated what each engine does](causal/) from the randomized actions the pilot already takes. We tested the adjustment during the two lessons, during LunarLander and in both phases. The clearest saving came from taking the lessons. [Compare time, actions and landings](causal/REPORT.md).

In [the return to LunarLander](return/), we tested each lesson separately, let pilots pass before the first update and measured what survived a second game. A pilot that had forgotten how to land could recover from 6 KiB of saved examples.

We then [gave those same examples to a newcomer](selection/) and tested whether a pilot could choose useful reminders from its own gameplay.

From the [RL folder](../#quick-start), run the full CPU comparison with the saved plan.

```sh
python run.py lander --workers 4
```

[Design](DESIGN.md) · [Results](REPORT.md) · [Prompt](prompt.txt) · [Lesson plan](curriculum.json) · [PPO](../src/lander_ppo.py) · [Specialists and merge](../src/lander_drills.py)
