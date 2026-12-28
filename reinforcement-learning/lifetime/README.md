# Does the tenth task cost less than the second?

**It depended on whether the agent could give up on a bad match.** I tried five pairs of decision problems. Each problem appeared at every point in the sequence. The agent either started over, kept training its latest policy, replayed old tasks into a shared policy, or retrieved an old network from a library.

![Acquisition cost by task position](comparison.png)

## A close match can be expensive

When a dispatch problem came back with different prices, reusing the first policy cut the work from 5,052 actions to 1,387. When a gate went from requiring **all** the requested keys to **any** requested key, every reused gate policy hit the 24,576-action limit. The library got slower overall. Ordinary continual fine-tuning had the greatest trouble retaining previous tasks.

## Try the old solution briefly

I added one rule after seeing the first experiment. If a retrieved policy still misses the target after four PPO updates, start over. The agent still pays for those attempts. On **12 new seeds**, with the same ten problems, this changed the result.

| Method | Actions at task 2 | Actions at task 10 | Actions over all 10 | Still meeting target at the end |
|---|---:|---:|---:|---:|
| Start fresh, keep all policies | 4,395 | 4,395 | 43,947 | 97.50% |
| Reuse the partner | 4,651 | 6,327 | 53,751 | 88.75% |
| Reuse with restart | 4,442 | 3,648 | 40,870 | 98.33% |
| Compressed updates with restart | 4,501 | 3,891 | 42,381 | 94.83% |

Task ten took 17.9% fewer interactions than task two with the restart rule. The paired 95% interval for savings was 77 to 1,434 actions. Against fresh training at task ten, the interval ranged from 30 extra actions to 1,455 saved. This experiment supplies family labels and guarantees that a late task has a related predecessor. It leaves open whether agents can discover useful matches on their own or transfer to unfamiliar families.

The original sleep experiment here used one 9,476-byte actor for all tasks. It kept 47.25% of them above target, compared with 7.50% for naive fine-tuning and 92.50% for independent networks totaling 94,760 bytes. Replay preserved some skills but the training cost exceeded starting over.

From the [RL folder](../#quick-start), run both experiments on CPU.

```sh
python run.py lifetime --workers 8
```

[Results](REPORT.md) · [Design](DESIGN.md) · [Environments](../src/lifetime_world.py) · [Training](../src/lifetime.py)
