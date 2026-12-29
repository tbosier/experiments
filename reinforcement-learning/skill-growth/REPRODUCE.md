# Reproduce the skill growth experiment

Run from `reinforcement-learning/skill-growth`. The [analysis plan](PLAN.md) fixes the six main seeds, schedule and comparisons. Three curriculum-only pilot students are archived separately. The [history window test](context.py) is exploratory.

## Inspect the results without training

Open [explorer.html](explorer.html) locally. The data is embedded and the page makes no network requests. Python 3.12 and NumPy 2.5 are enough to verify the files and regenerate the analysis.

```sh
python archive.py
python report.py --out runs/rebuilt
diff -u REPORT.md runs/rebuilt/REPORT.md
```

The analysis checks policy ancestry, training budgets, lane assignments, game order and scoring. See [files.csv](results/files.csv) for byte counts and SHA-256 checksums. The CSV files report rates as fractions. The main report converts them to percentages.

## Replay the trained models

We used Linux, Python 3.12, CUDA 13 and one GeForce RTX 5090. Training, the feasibility solver, environment simulation and policy evaluation require a GPU. NumPy and Python handle indexing, file I/O and summaries. The training scripts import the shared recurrent PPO and map utilities in [unlock-pickup](../unlock-pickup/). The dependency lock includes the exact revision of [XLand-MiniGrid](https://github.com/dunnolab/xland-minigrid/tree/0d306d1414dcb6e451358d94e7d9a91879462ee1), which retains its own license. These puzzles are custom environments.

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r ../unlock-pickup/requirements.txt
export PYTHONPATH=../unlock-pickup
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$PWD/runs/jax-cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python recheck.py
python context.py --root results --out runs/check-context.npz
```

The default replay uses the 30 curriculum policies included in Git. It checks each policy on all 24 drills, then checks the six broadest students on all nine new games before adaptation. Results are compared per layout, including the step of success. Small differences in floating-point arithmetic can change sampled actions across GPU or library versions.

The [release](https://github.com/tbosier/experiments/releases/tag/rl-growth-v1) adds the remaining policies and the training states. These commands verify both archives against the published hashes and restore missing files without overwriting existing files.

```sh
mkdir -p runs/downloads
gh release download rl-growth-v1 --repo tbosier/experiments --pattern 'growth-*.zip' --dir runs/downloads
python archive.py runs/downloads/growth-*.zip
python recheck.py --all
```

Every Safetensors file stores three independent parameter dictionaries stacked on their first axis. Load the first student's network like this.

```python
from safetensors.numpy import load_file
import jax
import pilot
import world
import workshop
from pathlib import Path

batch = load_file("results/main/701/full/policy.safetensors")
student = {k: jax.device_put(v[0]) for k, v in batch.items()}
test = workshop.banks(Path("results"))[-1]
start = world.subset(test, (8, slice(0, 1)))
c = pilot.blank(start)
hidden, logits, value = pilot.act(student, c.h, workshop.observe(start), c.prev, c.reward)
print(logits[0])
```

## Train from scratch

In the GPU environment above, a fresh checkout writes outputs under the ignored `runs/` directory. Existing complete phases are reused after checking hashes and ancestry. Use a separate working directory or a fresh checkout if changing training code or settings.

```sh
python workshop.py
python witness.py
python study.py --pilot
python study.py
python context.py
python recheck.py --root runs --all
python report.py --root runs --out runs/rebuilt-new
```

The pilot is optional. Each run regenerates its timed setup. The pilot paid for cold JAX compilation on the original machine. The main run used a warm compilation cache. A repeat training run can produce different weights. To start from the published maps instead of regenerating them, copy `results/maps.npz` and `results/maps.json` to an empty `runs/` first.

## How to read the files

- [courses.py](courses.py) lists the scene rules. [design.py](design.py) specifies all orders. In a pack, cycle over six tasks within each assigned group of lanes. Tasks at the start of a cycle can receive an extra lane. Starting at pack two, 64 lanes are reserved for the latest pack, 64 for earlier ones. The repeated-six group always cycles over six.
- [workshop.py](workshop.py) uses a 7×7 egocentric tile crop with transparent walls. The controller also sees the last action and reward. It has no inventory channel, task number, objective text or privileged map. A pocket holds one object. An unlocked door leaves the key in the pocket. Pressing a star removes it. Delivering requires the put-down action facing a bin with cargo in hand. Each scene ends on success or at 160 actions. Only success pays, with reward `1 - 0.9 * actions / 160`.
- The 33 pools each have 4,096 training slots. Smaller pools reuse training starts. We deduplicate by tile type, position, direction and pocket type, ignoring color. We hold out 64 starts per drill, 96 validation and 256 test starts per game. See [counts](results/maps.json) and [solver checks](results/solvability.json). The four values after the scene count for each solver row are successes, maximum moves and minimum and maximum non-movement actions used.
- [study.py](study.py) trains the 64-unit GRU using [PPO](../unlock-pickup/pilot.py) with 16-step truncated backpropagation. Each phase starts fresh episodes and Adam state. The learning rate follows `0.001 * (1 - 0.88 * update / budget)` with updates indexed from zero. Only the weights are inherited. Trials for a given seed and target use matched training random streams. Sampled evaluation uses the same per-layout Gumbel noise across students and checkpoints.
- In `results/main/`, folders 701 and 704 contain seeds 701–703 and 704–706. The label `full` means 24 drills. The label `repeat4` means four rounds of six. Both descend from the same `six` checkpoint. Independent branches live in `games/`. Sequential phases are in `increasing/` and `balanced/`. Each numbered phase inherits the previous endpoint.
- Each phase has a JSON record with budgets, timings and hashes. `data.npz` contains per-block seconds, lane IDs and per-update training metrics (episodes, successes, total reward, mean loss). Evaluation stores zero for failure and the move of first success otherwise. `val` is indexed by check, student, layout. `zero`, `selected` and `test` use student, layout. `previous` adds a leading prior-game axis. Drill results group 64 starts per exercise. `index` selects the validation checkpoint, with the last check used on failure.
- `policy.safetensors` stores the final network. `selected.safetensors` stores each student's confirmation or cap weights. `resume.msgpack` also includes optimizer, RNG, current boards and recurrent states. [recheck.py](recheck.py) shows how to restore these using the shared trainer. `context.npz` contains success steps indexed by student, game, window and test layout.
