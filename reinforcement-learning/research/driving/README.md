# Can search find a faster way to learn steering?

**Both searches rediscovered a familiar rule.** Take smaller steps as a state and action become familiar. A 49-setting grid for that rule matched the search winner on validation centering, test centering, departures and reward at **32,640 paired held-out checkpoints**. Symbolic search tried 4,608 programs per reward setting.

[Paired results and timings](REPORT.md) · [All conditions](summary.csv) · [Paired intervals](paired.csv) · [Simulator and search](lab.cpp)

The [follow-up tournament](gates/) compares eight representations and twelve updates, including these two decreasing-rate rules.

## What changed on new roads?

The goal is to spend 90% of steps within one unit of center. We matched 48 seeds across five unseen roads. Each iteration buys 256 transitions. Misses cost all 16 iterations. These drivers started from scratch and learned from the chosen action alone.

| Reward | Mean iterations, Q → tuned Q → search | Validation misses out of 240 | Centered after 4,096 transitions |
|---|---|---|---|
| Immediate | 11.25 → 5.80 → 5.28 | 111 → 30 → 37 | 85.93% → 92.09% → 93.05% |
| Delayed | 12.38 → 9.01 → 7.72 | 133 → 62 → 39 | 84.06% → 89.70% → 92.73% |

Tuning accounts for most of the speedup. Search saved a further 0.51 and 1.29 iterations on average. **An early pass could be fragile.** Of the 203 immediate and 201 delayed search runs that passed validation, 58 and 63 fell below 90% on independent retest.

**Prior experience helped with familiar steering.** A 2,048-transition lesson saved the discovered rule 3.16 iterations with immediate feedback and 3.96 with delayed feedback on roads 6–8. It also helped with double-strength steering. Reversing the controls on road 9 raised iterations from 1.35 to 10.73 and from 3.58 to 7.25 respectively. Values and visit counts carry over together, so we cannot isolate which caused the slowdown.

**Checking progress dominated the bill.** Across all roads, charging a fresh lesson per target raised training time from 23.8 to 60.9 µs immediate and 35.7 to 64.8 µs delayed. Including validation changed scratch → pretrained totals to 186.5 → 217.1 µs and 261.3 → 236.1 µs on this Mac.

**Trying the other actions helped default Q.** The simulator can replay both alternatives with identical wind, traction and turn. Each costs a transition, leaving 86 actual moves per iteration. Q improved to 5.60 and 9.59 iterations. The discovered rule took 5.41 and 7.92. Shared work cut its target CPU time to 10.0 and 15.1 µs. This comparison bundles extra information with shorter trajectories.

## Experiment

* **Task.** A 105-state table tracks offset, lateral velocity and turn. The driver chooses among three actions with 12% exploration. Immediate reward penalizes resulting offset and velocity. Delayed reward uses pre-action values. Both charge steering and departures immediately. Leaving the road resets offset and velocity.
* **Rules.** Default Q uses learning rate 0.25 and discount 0.92. Tuned Q selects 0.40 and 0 immediate, 0.60 and 0.35 delayed. Search combines two arithmetic operations over rewards, values, temporal-difference errors and visit statistics. Both winners (`found`) use `0.85 × TD / √n` subject to clipping, with discounts 0 and 0.35. TD is reward plus the discounted best next value (zero continuation after a departure) minus the current value. The delayed expression `min(abs(TD), TD / √n)` simplifies because visits start at one. The inverse square root was supplied. The `decay` grid tunes that rule directly. The `feedback` controller is hand-coded.
* **Search.** After practice on roads 0–2, fitness on roads 3–5 averages `centered − 2 × off + 0.15 × mean reward` at 0, 256 and 512 target transitions. Search uses seed 7621357, 48 generations of 96 new encodings and 32 survivors. Each candidate sees 36 seed-road pairs. Finalists and both full grids see 120 fresh pairs. Search cost 434,503,680 training transitions and 10.80 or 10.67 seconds per reward setting. Each grid used 19,568,640 and 0.50–0.54 seconds.
* **Evaluation.** Fitness seeds start at 722 and 16032 with stride 97. Development uses six seeds from 38000 and testing 48 from 88000, both with stride 107. Every checkpoint reuses validation (2,048 steps at seed + 51) and test (4,096 at seed + 52) streams with 64-step resets. Only validation selects the first pass. Results cover five fixed roads and one search per reward setting.

## Reproduce

Run `python3 report.py` here with Python 3.10+ and the standard library. It checks coverage and equality to the decay control and regenerates both CSVs and the report from [now](results/now/) and [late](results/late/). These folders include development data and search records. The [full Mac records](https://github.com/tbosier/experiments/releases/download/rl-transfer-lab-v1/road-search.tar.gz) include the selected action-value tables.

To rerun both searches on macOS with Clang, keep each build with its own `chosen.txt`. Timings vary between runs.

```bash
set -e
work="$(mktemp -d)"
mkdir "$work/now" "$work/late"
clang++ -std=c++17 -O3 -ffp-contract=off lab.cpp -o "$work/now/lab"
clang++ -std=c++17 -O3 -ffp-contract=off -DDELAYED lab.cpp -o "$work/late/lab"
for mode in now late
do
  (
    cd "$work/$mode"
    ./lab search > search.log
    ./lab dev >> search.log
    ./lab test >> search.log
  )
done
python3 report.py --input "$work" --output "$work"
echo "$work/REPORT.md"
```
