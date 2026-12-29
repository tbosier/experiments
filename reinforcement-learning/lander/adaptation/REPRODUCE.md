# Reproduce the adaptability study

Start in `reinforcement-learning/lander/adaptation` in the repository or the standalone archive. No API call is needed. The results contain the flight-by-flight outcomes. The matching home pilots and their charged costs come from [the preceding experiment](../causal/). Use Python 3.12. Keep `runs/` outside version control.

## Inspect without a GPU

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install numpy==2.5.4 safetensors==0.8.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python report.py --out runs/rebuilt --interactive
for f in REPORT.md comparison.svg *.csv; do
    cmp "$f" "runs/rebuilt/$f" || exit 1
done
```

Open `runs/rebuilt/explorer.html` in a browser. It runs locally. The upper table toggles the earlier learning bills and the evaluation point. The second section compares individual flights under secretly changed controls. It plots sampled positions and body orientation from the simulator. The two traces share starting seeds, physics, wiring and policy weights. A visible difference can come from the initial four actions. Select “Same probes, no remap” to isolate the remapping decision.

[measure.py](measure.py) checks the SHA-256 manifest, sources of transferred weights, outcome counts, validation decisions, the first four identical PPO updates before sleep and duplication of initial tests when the same starting model enters two different learners. It also checks that the reverse curriculum starts with exactly the same weights as training directly on the combined world.

## Train again

These commands require a CUDA-capable PyTorch build. The benchmark used an RTX 5090, PyTorch 2.14.1 with CUDA 13.0, Gymnasium 1.2.3 and Box2D 2.3.10. The lesson archive was produced earlier on this same machine. Use the same environment and build for the best chance of exact trajectory replay. Changing the driver, hardware, numerical kernels or simulator can change results. The matched branches within one run must agree.

Continue in the same shell on Linux.

```sh
uv pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
uv pip install -r ../../requirements.txt
export PYTHONPATH=../causal:../../src PYGAME_HIDE_SUPPORT_PROMPT=1
nice -n 16 python verify.py
nice -n 16 python practice.py
nice -n 16 python sequence.py
nice -n 16 python inflight.py
nice -n 16 python dream.py
nice -n 16 python retention.py
nice -n 16 python order.py
nice -n 16 python combination.py
python report.py --root runs/main --out runs/retrained --interactive
```

The main training programs resume completed trials. In the recorded GPU simulator follow-up the process stopped during the second seed. We reused the finished first seed, restarted the unfinished one and included every seed. The reported times measure completed training runs. Use a new output directory with the same `--root` on each program for a separate run. To inspect one pilot first, add `--seeds 41` to the training and evaluation commands except the final combination check, which requires the full set. The full report expects all six seeds. Training uses CUDA. Box2D and the episode control loop run serially on the host. Our benchmark used one low-priority CPU core and one GPU job at a time. The GPU simulation in [dream.py](dream.py) is approximate, so we use the real Gym task for every reported landing rate. To rebuild the earlier pilots from scratch as well, follow the [original instructions](../causal/REPRODUCE.md) in the full repository. This experiment uses the archived home weights for consistency.

## Reconstruct the methods

- [worlds.py](worlds.py) configures default gravity −10 or stronger −11.75. Wind uses power 15 and turbulence 1.5. Gymnasium scales impulse with module constants. A scoped override changes one power at a time and restores it before another task. Do not mix power settings within one process at the same time.
- [learner.py](learner.py) uses 16 lanes × 256 steps, GAE with discount 0.995 and decay 0.97, six epochs, minibatches of 256, clip 0.2, entropy coefficient 0.006 and fused Adam. The actor and critic have two 64-unit tanh layers. A CUDA graph captures one optimization epoch. [verify.py](verify.py) compares two successive updates for each method against the earlier uncaptured optimizer. It also checks physics changes and synthetic control permutations.
- [practice.py](practice.py) saves the policy at 0, 4, 8 and the selected endpoint. The files contain policy parameters for evaluating or starting new training with fresh optimizer state. Full optimizer state is not archived. The engine-effect arm additionally stores estimates by update and fold. [The estimator](../causal/effects.py) uses randomized action probabilities to fit contrasts with coasting and adjusts PPO's advantage terms. It fits anew each update.
- [sequence.py](sequence.py) restarts the critic, optimizer and random streams at each stage. To match action counts, mixed training rotates which lanes draw from each world after every update, resuming the dormant trajectories on their next turn. The first gravity run is shared by direct and sequential methods. The same stages have their own weights in the sleep arms.
- The home notebook holds 256 synthetic states and corresponding home logits. Subsequent notebooks are uniform samples of 256 states from the most recent online rollout, relabeled with the policy before rehearsal. All 12 values per example use FP16. Each of two offline sessions draws 128 old and 128 new examples per step and minimizes cross-entropy at temperature two for 64 Adam steps. The second notebook for a world supersedes the provisional one. No test episode is a source of notes. The online optimizer continues within the stage.
- [inflight.py](inflight.py) calibrates four actions on 16 independent starts per familiar world. A control signature comprises the effect relative to coast on two velocities and spin. The best assignment minimizes the sum of squared errors over the six possible mappings. The separate world selector uses the nearest three-component coast response. The braking rule multiplies negative vertical velocity by the square root of the ratio of reference to estimated net braking, clipped to 0.8–1.6. The definitions and assumptions are in [PROBES.md](PROBES.md). [combination.py](combination.py) applies the same lookup to a new shuffle with weaker thrust.
- [retention.py](retention.py) rechecks earlier worlds before and after exactly eight weak-engine updates. It reuses a score only when the policy hash, world and starts match. [order.py](order.py) tests the additional practice controls on the reserved “memory” starts. Only the main weak-engine experiment uses a time-to-pass budget beyond eight updates.
- [dream.py](dream.py) searches 12 input gains and cross terms with the cross-entropy method, retaining ten of 64 candidates per round. The simplified GPU simulator uses approximate thrust, drift, rotation and touchdown costs, with no terrain or leg joints. Varied practice samples gravity magnitudes from 8.5 to 11.9 with changing gust and torque profiles. Fixed practice uses magnitude 10 and no wind. Both have engine noise. The final affine map is folded into layer one and numerically checked. See [DREAMS.md](DREAMS.md).

## Reading the files

`results/<seed>/<world>/<method>/result.json` records the validation curve, test flights, counts, clocks and hashes. Each score triple contains reward, episode length and the indicator for Gymnasium termination with +100 reward. The simulator also permits out-of-bounds failure and a 1,000-step time limit. A success is the game’s own landing event, which can occur away from the exact pad center.

The `selected` field is the first passing validation checkpoint or null on failure. The storage directory may include extra evaluations beyond the first pass. [trials.csv](trials.csv) bills only the selected checkpoint or cap and separately reports the fixed update-8 comparison. The `total_updates` field counts PPO updates. `offline_updates` counts imitation steps. The matched home controls have additional timing in [order.csv](order.csv). The optional in-flight rules have their own calibration and inference costs. The warm learning clocks exclude setup, evaluation and file writes.

In [differences.csv](differences.csv), subtract the reference column's method from the named arm. Values such as 0.12 for a success difference mean 12 percentage points. Bootstrap sampling keeps pilots paired and averages repeated observations within each training seed. No correction for multiple comparisons was applied. Shared starts, six training seeds, one main task order and the targeted hand-designed control curriculum limit generalization.
