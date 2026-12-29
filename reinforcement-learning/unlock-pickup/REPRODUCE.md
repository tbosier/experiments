# Reproducing UnlockPickup

Run these commands from `reinforcement-learning/unlock-pickup`. The [report](REPORT.md) and [offline viewer](explorer.html) open without a training environment. The full study uses a separate JAX environment from the PyTorch experiments.

## Check the measurements without training

With Python 3.12 and NumPy 2.5 installed, run

```sh
python archive.py
python report.py --out runs/rebuilt
```

The first command checks included files against [files.csv](results/files.csv). The second rebuilds the report, SVG, CSVs and browser viewer. Keep the resulting HTML local to use the viewer. It embeds measured states and actions for the first six test layouts, with all six original Full hand policies, including the failed one. It makes no network requests.

## Use saved policies

We used Linux, an RTX 5090, CUDA 13 and Python 3.12. The [pinned environment](requirements.txt) includes [XLand-MiniGrid at revision 0d306d1](https://github.com/dunnolab/xland-minigrid/tree/0d306d1414dcb6e451358d94e7d9a91879462ee1). Upstream simulator code retains its own license. The study imports it as a dependency.

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$PWD/runs/jax-cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python verify.py
```

[verify.py](verify.py) loads six included policies, checks the starting parameters and note dimensions, then scores 3,072 episodes on the GPU. It requires agreement with the stored results. Different kernels can alter actions near ties. Training is stochastic and the same seeds need not reproduce identical weights. The published checkpoint replay was checked on the original setup.

The free-standing FP32 policy files contain three networks along the leading dimension. For example, this loads model 301 and predicts one action on its first test layout.

```python
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
import jax
import pilot
import world

q = load_file("results/main/full-301/policy-512.safetensors")
net = {key: jax.device_put(value[0]) for key, value in q.items()}
board = world.subset(world.banks(Path("results/maps"))[2][-1], slice(0, 1))
c = pilot.blank(board)
hidden, logits, value = pilot.act(net, c.h, world.observe(board), c.prev, c.reward)
print(np.asarray(logits[0]))
```

Actions 0–5 are forward, turn clockwise, turn counterclockwise, pick up, put down and toggle the door. The test samples logits using fixed Gumbel noise. A separate greedy test takes the highest score.

### Optional downloads

[The matching release](https://github.com/tbosier/experiments/releases/tag/rl-unlock-v1) contains three optional archives. The policies ZIP is enough for inspecting the remaining phase endpoints. The larger archives preserve model, optimizer, step, simulation and random state where relevant. The catalogue records [sizes and SHA-256 digests](results/archives.json). From this directory, with the GitHub CLI installed, use

```sh
gh release download rl-unlock-v1 --repo tbosier/experiments --pattern 'unlock-*.zip' --dir runs/download
python archive.py runs/download/unlock-*.zip
python verify.py --all
```

The importer verifies names, archive hashes and file contents and leaves existing files alone. The extended check re-evaluates all 90 online and 36 offline endpoints on the same 512 held-out starts. It also verifies the action-layer swap, optimizer counters and starting weights.

## Retrain

The following commands use `runs/` for experiments and leave the published `results/` alone. Start in a clean checkout to make a fresh run. The GPU check raises an error if JAX selects CPU. Host work includes compilation, file I/O, map deduplication and statistics. A low priority and four logical host CPUs were used locally for the Python processes. No LLM calls or API keys are needed.

```sh
nice -n 15 python world.py
nice -n 15 python train.py pilot
nice -n 15 python train.py main
nice -n 15 python sleep.py
nice -n 15 python confirm.py
nice -n 15 python probe.py
nice -n 15 python verify.py --root runs --all
python report.py --root runs --out runs/summary
```

Rerunning a training stage resumes at the last verified block. Use unchanged settings, maps and code for a resume. For previous results, copy the restored measurement directories into an empty `runs/` folder if you want to work from them. Never point a new training process at the public reference data. The full run retains roughly 1 GB of checkpoints plus dependencies and JAX caches.

## Design and checks

- [world.py](world.py) uses the simulator's reset distribution, action function and 7 × 7 transparent egocentric view. The three goal predicates are specialized for speed. The stock task uses a 6 × 11 board and a limit of 288 actions. Successful collection on step s earns 1 − 0.9s/288. Every other target step gets zero. The single-room tasks use a 6 × 6 room padded outside the wall and a 144-action limit. In Exchange, the agent begins with a grey object of a different shape. For the two pickup drills, visible initial observations are identical within each pair.
- Five [scripts](results/maps/sanity.json) test the required mechanics. A further 18,432 steps compare observations, transitions, pockets, rewards and termination with upstream UnlockPickUp. Training samples from a bank of 32,768 unique colored target layouts and initial poses. Training, validation and test sets are deduplicated by actual grid contents and starting pose, including orientation. The 12 new pairs get 640 additional validation and test layouts excluded from all earlier target sets. They share the original training bank. Distinct colors or starting poses can share geometry. EmptyRandom has only 60 distinct poses here, so we use 44 for training and 16 for testing. Other lesson tests use 512 each.
- [pilot.py](pilot.py) uses tile and color embeddings, a 2 × 2 convolution, a 64-unit encoder and a 64-unit GRU. The input includes the previous action and previous reward, cleared on resets. No global map, inventory bit or progress cue is supplied. Actors and critics share features. PPO uses 128 environments, 64 steps, 16-step recurrent chunks, four epochs of two minibatches, discount 0.995, GAE 0.97, a 0.2 clip and 0.01 entropy coefficient. Adam uses gradient clipping at 0.5, with learning rate 0.001 decaying linearly toward 0.00012 per phase. Episode timeouts end the finite-horizon return. GPU batches contain three networks with independent gradients and optimizer state.
- [train.py](train.py) allocates environment lanes to interleave lessons. Full hand uses 64 Unlock, 32 Collect and 32 Exchange lanes for 128 updates. Empty hand reallocates the Exchange lanes to Collect. Joint uses 96 target, 16 Unlock, eight Collect and eight Exchange lanes throughout. Only staged arms start a fresh optimizer at the switch. [confirm.py](confirm.py) adds a scratch group on the same staged optimization schedule. All arms share one initial network within each training seed. The reset branch reuses the Full hand preparation state and restores just its initial action weights and biases.
- [evaluate.py](evaluate.py) scores all checkpoints on fixed layouts with common random draws. Never select a checkpoint by test score. A pass records the **second** successive check at or above 80%. In the combined task, we record first events along with invalid pickup and drop attempts. [probe.py](probe.py) separately measures the effect of clearing memory at inference. It checks intact episode outcomes against the original test arrays.
- [sleep.py](sleep.py) creates 64 streams of 32 actions on training layouts for each of four tasks. Each stream starts at a reset. Each decision stores 49 tile/color bytes, the previous action (6 denotes reset) and six FP16 logits. The previous reward at live steps is always zero. The recurrent state is reconstructed by running the recorded sequence. At each update we draw eight streams per task with replacement, using the same draws for paired students. We fit soft action targets at temperature two with a centered logit penalty. The separate value output receives no loss. The returning student starts at the final Full hand policy. Its paired beginner starts from the original random weights. This phase is supervised imitation, separate from online PPO.

## Reading the files

For an online group, `curve.json` records the leading batch order, actual environment counts, block timings and checkpoint hashes. In each `scores-*.npz`, rows of `val`, `test`, `greedy` and `lessons` are indexed by policy, layout and [measurement column](evaluate.py). The four lesson blocks contain 16, 512, 512 and 512 cases. The `train` array holds episode count, successes, reward sum and loss per update and policy. A zero first-event time means it was never reached. Counts of attempts include repeated actions.

The pilot seed 1009 was excluded. An earlier debugging run had failed to switch two students to the combined task. It was discarded before the study. The recorded pilot uses the corrected schedule and every block asserts its actual task allocation. The pilot checked lessons on a training subset. The main study and confirmation use held-out lessons. [The original six-seed comparison](protocol.json) and [the additional comparisons](FOLLOWUP.md) are reported separately.
