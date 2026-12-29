# Reproduce the steering and rescue study

Work from `reinforcement-learning/research/controller` in a full checkout. The MacBook used Python 3.12.16 on Apple silicon and four workers. Replay uses no LLM or GPU.

## Rebuild the tables and test the cuts

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install numpy==2.5.4
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python report.py --out runs/rebuilt
python plot.py --dir runs/rebuilt
python rescue.py --audit
python checks.py
for f in costs.csv outcomes.csv paired.csv pilots.csv comparison.svg; do
    cmp "$f" "runs/rebuilt/$f" || exit 1
done
```

[report.py](report.py) checks the hashes of all twelve saved actors, episode schedules, gate decisions, pairing, action billing and counts. [checks.py](checks.py) changes every held-out pilot’s labels in turn and checks that the model used for that pilot and its decisions stay identical. It also reproduces the three-reading rule’s first remaps directly from the raw spin traces and demonstrates the alternating-command failure. The [repository audit](../verify.sh) runs these checks.

## Run the simulations from the saved actors

Continue in the same shell. Use a fresh output directory. Each stage stops on existing data. Run one stage at a time. Box2D has process-wide engine parameters. The stage driver parallelizes with isolated processes.

```sh
uv pip install gymnasium==1.2.3 box2d==2.3.10 pygame==2.6.1 safetensors==0.8.0
export PYGAME_HIDE_SUPPORT_PROMPT=1
nice -n 12 python bench.py screen
nice -n 12 python rescue.py --out runs/b
nice -n 12 python bench.py dev
python gates.py runs/a
nice -n 12 python bench.py filters
python gates.py runs/a
nice -n 12 python bench.py test --winner three
nice -n 12 python bench.py context --winner three
nice -n 12 python trace.py
nice -n 12 python bench.py pair --winner repeat
python report.py --root runs --out runs/new
python checks.py --root runs
```

These commands follow the measured advancement path. [gates.py](gates.py) rejects a named candidate that missed its previous gate. Floating point differences can change trajectories and eligibility. If the gates differ, keep the new files separate. The report is an audit of this particular study and requires the original advancement decisions. The original Mac ran the three-reading test and context batches before the filters, then evaluated filters before opening those two results. Replaying here runs filters first. The workers use fresh environments and no shared mutable parameters across batches.

The measured [initial driver](https://github.com/tbosier/experiments/blob/ef4088f31258dbea31b5831b19fd7490a0c0b547/reinforcement-learning/research/controller/bench.py), [filter extension](https://github.com/tbosier/experiments/blob/f21fba9966f9c0cbfd37a03c04a93a9a46776986/reinforcement-learning/research/controller/bench.py) and [first-response extension](https://github.com/tbosier/experiments/blob/b728d494fcae7f8e606d5aca38adb311be6423b5/reinforcement-learning/research/controller/bench.py) are in history for comparison with the hashes. We subsequently moved the schedule and admission checks to gates.py. The [rescue note](rescue.md) explains the separate collection and fitting scripts. The simulator pilot code and [earlier training instructions](../../lander/adaptation/REPRODUCE.md) are in the repository.

## Controller details

* For the first study use exactly the old pilots from `both/series/actor-8.safetensors` with the seed-specific paths in [flights.py](../../lander/reliability/flights.py). For the scratch comparison use the selected weak checkpoint or the capped endpoint. Pilot choices are greedy. [router.py](../../lander/reliability/router.py) receives its intended action history and smooths unexplained drift. The remapper sees the buttons it actually issued. Neither estimator is given a fault label.
* With sign $s$ and delay $d$, approximate spin change by $0.04s u_{t-d}$. The rolling rules cap each squared residual in units of $0.014$ at 16. Compare the best sign-specific eight-tick loss or sum the relative weights $\exp(-L/2)$ by sign. The first rule holds on a tie. The second requires 95% agreement to change either way.
* [belief.py](belief.py) starts the normal, immediate mode at 0.97 and the other three at 0.01. Stay probability is 0.998. Predict probabilities before observing the next motion. Multiply by a Gaussian likelihood with a small constant floor to downweight anomalous motion. Both filters require 95% support and a nonzero sum of the last two side codes. The fixed model uses the same 0.014 dispersion. The second mixes the first two moments of background torque separately per mode. It starts with standard deviation 0.009, uses a 0.0015 random-walk scale and approximates outlier handling by shrinking the Kalman gain. The likelihood comes before the torque update. These are heuristics with no calibration guarantee.
* [single.py](single.py) uses the [predeclared thresholds](PLAN.md). For the initial spin calibration, reset separate home and wind environments at seeds 171000000 through 171000019. Per seed run eight repetitions of buttons `0, 1, 2, 3, 1, 3`. Group the difference in observation 5 by issued button. The summary informed the gates. We did not retain those 40 short traces.
* To run the confirmed rule in an existing batched loop, create `Wiring(batch_size, "three")` at reset. At each tick send `memory.decide(obs, pilot(obs))` to the simulator. Inputs are the eight raw Gymnasium readings and the intended integer buttons. Allocate new state when resetting a batch. In the measured driver, finished slots are ignored until the whole batch resets. A continuously resetting vector environment would need per-slot resets.

## Records

Each file `results/a/STAGE.csv.gz` stores pilot, simulator seed, condition, arm, outcome, duration, return, final horizontal position and diagnostic counters. The adjacent JSON has actor hashes, software versions, stage wall time and per-job arrays of simulation seconds, policy seconds included in simulation, prefix replay seconds and checked command count. Worker seconds overlap. The second policy pass recomputes actions from observations alone for every unprivileged arm. The truth-assisted arm is excluded. The separate trace check regenerates the simulator and verifies outcomes at the precision retained.

Ticks start at zero. A value of −1 means no event. A cue is the first nonzero delivered jet during reversal for which the current and preceding command codes are not opposites. `first_cue` is the next observation time. This timing convention compares the two supplied lags. It is only a proxy in the two-tick stress test. `detected` is the first airborne decision using reversed mapping during the fault. `correct_after_cue` requires a decision on or after the cue. `restored` records the first normal airborne mapping after restoration on a flight with a prior detection. Misses count as infinite delays. `wrong_buttons` compares the command sent against the sign at issue time, while `main` and `side` count delivered burns.

`results/a/trace.npz` packs airborne transitions in [task order](trace.py). `length` splits the flat `issued` and `change` vectors by flight. `results/b/` contains the recorded [counterfactual branches and cross-fitted coefficients](rescue.md). Plot and summary calculations need only these records and the existing checkpoints.
