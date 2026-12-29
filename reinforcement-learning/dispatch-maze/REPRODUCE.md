# Reproduction guide

Work in `reinforcement-learning/dispatch-maze` with the rest of the repository present. The [main design](PLAN.md) and [individual timing design](SOLO.md) were recorded before their respective training runs. The second experiment followed the first results.

## Inspect the data

Use Python 3.12 and NumPy 2.5.4 for the offline reports. All endpoint policies are included in the checkout.

```sh
python archive.py
python report.py --out runs/rebuilt
diff -u REPORT.md runs/rebuilt/REPORT.md
```

Open [explorer.html](explorer.html) locally. It contains the first 32 test trips for each start in the two eight-stop experiments, at zero updates, the pass or cap checkpoint and the final budget. Choose the final budget to match new experience exactly. A replay can show a worse trip for the better agent.

## Check the GPU results

We used the pinned Linux CUDA 13 environment from [UnlockPickup](../unlock-pickup/). The simulation, sampling, network training, breadth-first solver and policy scoring require a GPU. Host tasks include JAX compilation, removing duplicate maps, recording times, saving checkpoints and summarizing scores.

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r ../unlock-pickup/requirements.txt
export PYTHONPATH=../delayed-recall:../unlock-pickup
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$PWD/runs/jax-cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python audit_maps.py --root results
python replay.py --root results
```

The first command after setup uses independent breadth-first distances to construct shortest paths and plays them back through the simulator on every split. The second recreates starting parameters, reloads endpoints and checks test statistics, sample actions and original lookup answers. It also replays the individual timing endpoints. Exact action equality used the recorded JAX version and GPU. Different hardware can change sampled actions through small numerical differences.

To check the selected checkpoints and optimizer state too, download the [release](https://github.com/tbosier/experiments/releases/tag/rl-dispatch-v1) and restore its two bundles.

```sh
mkdir -p runs/downloads
gh release download rl-dispatch-v1 --repo tbosier/experiments --pattern 'dispatch-*.zip' --dir runs/downloads
python archive.py runs/downloads/dispatch-*.zip
python replay.py --root results --full
```

## Train

Use a fresh output directory for new code or settings. The scripts reuse completed phases in `runs/` and verify their files. For the main run, the old reader comes from the versioned [short-game endpoints](../delayed-recall/results/main/notes/). Their recorded lesson costs are included. The individual replication relearns this lesson for every seed.

```sh
python audit_maps.py
python simulate.py
python solo.py
python replay.py --full
python report.py --root runs --out runs/retrained
```

The optional feasibility code in `practice.py` uses pilot weights from the [earlier release](../delayed-recall/REPRODUCE.md). The pilots are excluded from the tables. Timing will vary with hardware load and compiler caches.

## What the model sees

- A 9 × 9 map has walls at columns 2 and 6, with one door in each. Geometry splits exclude repeats of the two openings plus the unordered set of four docks, even under label permutations. The splits have 32,768 training, 1,024 validation and 4,096 test layouts.
- Each of four customers has a different dock. Orders arrive one at a time. The vehicle moves one cell per tick. Invalid moves use a tick. Reaching the required cell automatically loads or delivers the parcel. The limit is the shortest path plus half its length rounded up, plus four, capped at 240.
- Progress training gives one point per stop, 0.08 times the decrease in shortest distance to the current stop and a cost of 0.01 per move. The sparse version gives one point per stop only. Neither model input contains a reward, true path length or expert action.
- The one-layer four-head Transformer reads four customer-to-dock tokens and a query. The single-layer query is invariant to permutations of the notes. For speed, the training graph evaluates all 24 possible books and four queries for the current weights and looks up the requested probability vector. This temporary table takes 1,536 bytes per agent. Gradients pass through it. No stored answers come from the solver.
- Each possible dock has six features about displacement and location relative to walls. The model averages them with the reader's probabilities. The navigator sees this vector, door geometry, position, valid directions, current pickup geometry and a bit indicating whether a load is required. It decides how to use the pickup and dock inputs. Only the single-destination lesson supplies the true dock directly.
- The navigator is a 29 → 64 → 64 → 5 tanh network with four action logits and one value. Both components train jointly unless the reader is frozen. All arms reset optimizer and episode state. For each update PPO collects 128 × 64 actions and runs four epochs with two minibatches per epoch, discount 0.995, GAE decay 0.95, clipping 0.2, entropy coefficient 0.01 and Adam with the learning rate decaying linearly from 0.0015 toward 15% of its initial value. See [agent.py](agent.py).

## Saved artifacts

- [Inventory](results/files.csv) lists paths, byte counts and SHA-256 digests. [Bundle metadata](results/archives.json) covers optional downloads. A phase's `record.json` identifies its seeds, inputs, files and elapsed time. Setup files contain compilation times.
- `results/main/FIRST/GAME/ARM` holds four policies in seed order. `end.safetensors` contains final weights. The optional `selected.safetensors` stacks each seed's own stopping checkpoint. `state.msgpack` includes final weights, optimizer, random state and current episodes. Each solo seed has separate files for both starts and its reader lesson.
- In the main `data.npz`, validation has axes check, seed, layout, field. Test arrays use seed, layout, field. Fields are success, elapsed moves, completed stops and blocked moves. The movement codes 0–3 denote left, right, up and down. Only the first elapsed-move count in each saved trace is meaningful. Training metrics are completed episodes, wins, summed rewards and mean loss. The reader table uses check, seed, book, customer and dock.
- `results/recall.npz` contains sampled answers for the original [4,096 delayed-recall queries](../delayed-recall/results/test/) at the three checkpoints, including repeated dock values absent from dispatch. This measures the lookup skill separately from driving.
- [trials.csv](trials.csv) and [solo.csv](solo.csv) have one row per start and seed. [curve.csv](curve.csv) holds each validation check. [summary.csv](summary.csv) aggregates the main seeds. [differences.csv](differences.csv) reports paired bootstrap contrasts. In the single-destination lesson, a 48-update limit and two passing checks give a charged cost of 48 in this run. Transferring its navigator always costs the full lesson.
