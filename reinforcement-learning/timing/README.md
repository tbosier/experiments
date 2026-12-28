# How much faster is starting from experience?

**Reusing a trained pilot reached our original target 4.72× as fast.** This is the cost of adding one new skill when the landing pilot already exists. The speedup depended heavily on how good a pilot we wanted.

![Training and sleep costs on a 5090](comparison.png)

I timed one agent at a time on an RTX 5090. The new task was to fly through 12 moving beacons on the [tight course](../relay/). Each figure averages 12 paired training runs. The original target required two consecutive checks averaging at least 10 beacons. At that point, on 512 other courses per seed, scratch finished **97.09%** and transfer finished **87.70%**. The scratch policy usually overshot the threshold.

| Required average | Scratch training | Transfer training | Pilots reaching the target, scratch / transfer |
|---|---:|---:|---:|
| 10 | 2.004 s | 0.424 s | 12 / 12 |
| 11 | 2.096 s | 0.903 s | 12 / 12 |
| 11.5 | 2.242 s | 2.142 s | 12 / 12 |
| 11.9 | 2.635 s | 11.035 s | 12 / 2 |

The last three criteria were added after seeing early results. The times include the full cost of runs that missed the target. At 11.5 there was no clear advantage. At 11.9 scratch was much more reliable.

**What did sleep buy?** After qualification, 512 offline updates added 1.71 s. The full 3,072 added 10.06 s. Neither used more simulator actions. The student can replace both active pilots using 20,500 bytes of weights, down from 91,156 bytes. A [separate tiny student](../relay/REPORT.md) was competitive in an earlier experiment. We have yet to test whether sleep makes a third task faster to learn.

The quality of the teacher mattered. After the full 262,144 flight actions, the two pilots together completed 95.49% of courses and landed 97.83% of the time. The single student after 3,072 offline updates scored 95.64% and 97.75%. Starting sleep as soon as the teacher qualified gave the student 86.67% and 97.00%.

**What if the first pilot didn’t exist?** The transfer source used 589,824 training actions, so training it just to save 36,864 moves on this course would cost more than starting from scratch. The [full accounting](REPORT.md#what-if-we-start-with-no-pilots) includes training both tasks from zero and the one-time planner costs.

Run from the [RL folder](../#quick-start). Use a CUDA-enabled PyTorch installation for GPU timing. To check the same code on a CPU, use `--device cpu`. Simulation workers only affect the final landing evaluation.

```sh
python run.py timing --device cuda --workers 4
```

[Design](DESIGN.md) · [Full results](REPORT.md) · [Raw times and scores](scores.csv) · [Timed training](../src/timing.py) · [Retention checks](../src/timing_landings.py)
