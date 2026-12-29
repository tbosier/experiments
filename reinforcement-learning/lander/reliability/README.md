# Can we improve a frozen LunarLander pilot in wind?

**All six pilots improved in both windy tests.** We took one coast step and kept track of motion that the pilot's commands failed to explain. Feeding that estimate into the existing network brought landings in wind from 52.6% to 64.8%. In high gravity plus wind the increase was from 29.6% to 37.2%. The same adjustment gave little benefit in calm conditions.

[Results and failure counts](REPORT.md) · [Protocol and follow-ups](PLAN.md) · [Every comparison](scores.csv) · [Original training](../adaptation/) · [Standalone archive](https://github.com/tbosier/experiments/releases/download/rl-walking-v1/lander-reliability.zip)

## On a weak engine, how much did pretraining buy?

We replayed the six saved PPO pilots on the same 128 fresh starts per pilot. The sequence learned steering and throttle, ordinary flight, stronger gravity, wind, then both. Scratch learned directly on an engine with 18% less thrust. We kept all six scratch models, including the two that missed the old validation threshold.

| One pilot, averaged across seeds | Scratch on weak engine | Prior sequence on arrival |
|---|---:|---:|
| Landings on weak thrust | 63.3% | 82.3% |
| New PPO updates | 69.33 | 0 |
| Total updates including lessons | 69.33 | 74.67 |
| Total actions | 283,989 | 207,531 |
| Total training time | 13.89 s | 7.33 s |
| FP32 actor weights | 19,984 B | 19,984 B |

The first-flight difference was +19.0 percentage points on these starts. Scratch took 1.90× as long in this comparison. It had more updates of different sizes. This compares two saved endpoints with different scores. The [previous study](../adaptation/REPORT.md) also timed both against the same qualification check. Sequence pilots needed **8.67 further updates and 1.73 s** versus **69.33 updates and 13.89 s** for scratch. Including earlier practice gave **9.05 s versus 13.89 s**, or **1.53×**. These clocks come from the previous GPU training runs. The Mac ran new tests and controller searches only.

## Detecting drift

When a pilot fires an engine, we approximate the resulting change in sideways speed and rotation. We subtract those effects from the actual motion and smooth what remains. On the next step a small adjustment makes the existing policy react sooner. The estimate includes errors from the simplified model, engine noise and contacts. It is an imperfect estimate of wind.

We tuned 18 settings on separate windy starts with one development-selected actor. The selected adjustment added 16 times the smoothed horizontal residual to sideways velocity and 8 times the smoothed angular residual to rotation rate. It left the descent input unchanged. [The formula and routing test](router.py) are hand-written. The policy has no wind label. We froze those gains and [replayed all six pilots](replicate.py) on 256 new starts in each world. Both arms spent the same opening step coasting. Wind alone gained 12.2 percentage points, with a 95% paired interval of 8.7 to 15.8. Both changes together gained 7.7 points, with an interval of 4.8 to 10.6.

The correction needs **zero extra PPO updates and no extra neural weights**. It uses per-flight state and fixed coefficients. Selecting the coefficients cost 8.79 seconds and 485,529 game actions on the Mac. The six-pilot follow-up cost 104.69 seconds of testing. These costs matter for a new application.

## Where it failed

* In gravity plus wind the corrected pilot suffered **840 hull impacts, 112 escapes and 12 timeouts in 1,536 attempts**. The remaining 572 were landings. The game counts a stationary landing away from the center as a success. The CSV also counts landings within 0.2 normalized horizontal units of center. These are game outcomes. The study gives no real-world flight safety estimate.
* Averaging six networks used 119,904 weight bytes and about 43.96 seconds of earlier training across all six. It landed 84.4% on weak thrust and 26.6% in the combined condition. Choosing one pilot on separate development episodes gave 89.1% and 43.0%. Selection also required access to all six.
* A hand-built slow descent controller landed 254 of 256 weak-engine flights but only 35 of 256 with gravity and wind together. Switching based on one coast step missed many calm flights. Strong results on one condition hid serious weaknesses elsewhere.

## Reproduce

Start in this folder with the saved actors in `../adaptation/results`. For the report alone use Python 3.12 and NumPy. Raw files store episode seed, outcome, step count, return and final horizontal position. [The audit](report.py) verifies the hashes of all twelve input actors, start schedules, controller choices and counts.

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install numpy==2.5.4 safetensors==0.8.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python report.py --out runs/rebuilt
cmp REPORT.md runs/rebuilt/REPORT.md
cmp scores.csv runs/rebuilt/scores.csv
```

To run all four comparisons, continue in that shell. The original was one low-priority process on an Apple silicon Mac with the serial Box2D simulator and batched NumPy inference. Timing varies. Small numerical differences can change trajectories.

```sh
uv pip install gymnasium==1.2.3 box2d==2.3.10 pygame==2.6.1
python flights.py
python approach.py --first runs/flights.json
python router.py --first runs/approach.json
python replicate.py --first runs/router.json
python report.py --root runs --out runs/new
```
