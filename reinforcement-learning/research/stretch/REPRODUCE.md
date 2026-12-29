# Reproduce the Stretch pilot

Work from `reinforcement-learning/research/stretch`. The [initial plan](PLAN.md) and [longer baseline](FOLLOWUP.md) describe the two runs. The model assets retain the upstream license and stay outside this directory.

## Audit without a GPU

Use Python 3.12 and NumPy. The following commands write fresh reports in an ignored directory.

```sh
mkdir -p runs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python report.py --out runs/trials.csv
python chart.py --out runs/reaching.svg
cmp runs/trials.csv trials.csv
cmp runs/reaching.svg reaching.svg
```

[The audit](report.py) checks the run files against the saved source hashes, verifies the target splits, matches every transferred initialization to its source weights, recomputes qualification from the validation counts, and checks every held-out outcome from the 3-D error samples. It recomputes the actor commands from the stored observations in NumPy. This checks inference and scoring. Rebuilding the underlying dynamics requires the simulator.

* `results/SEED/metrics.json` contains setup and wall times, training rewards, per-update seconds, per-check validation counts and held-out test summaries. `extended/` contains the independent rerun of fresh PPO on the same seed through 48 updates.
* The original experiment saves an actor every two updates including zero. The longer run saves updates 0, 8, 16, selection and 48. Each actor NPZ contains two FP32 matrices named `0.weight` and `2.weight`. For signed world-frame error in **metres**, inference is `tanh(tanh(10 * error_yz @ W0.T) @ W2.T)`. Load with `numpy.load` or [load_actor](benchmark.py). These checkpoints support inference and actor-only transfer. They omit the critic and optimizer.
* Each `trials.npz` has arrays suffixed `_errors` (128 goals × 15 samples × xyz in metres), `_commands` (128 × 14 × two bounded actions) and `_passed` (128 Boolean outcomes). Subtract the current error from the initial error to recover fingertip midpoint displacement. The common world origin is recorded in `metrics.json` as `origin_m`. The files contain held-out trajectories only.
* In [trials.csv](trials.csv), `selected` means first passing validation checkpoint or the cap if no check passed. `passed` says whether any validation check through the listed update met the criterion. `test_passes` is out of 128 independent test goals. A row at a fixed update and a selected row may refer to the same checkpoint. `checks_s` includes all checks through that row. A zero-shot check costs evaluation time even though it uses no new training.

## Rerun physics and learning

Use a fresh CUDA environment with the versions below. Install Torch from its CUDA wheel index. Use the [scene download instructions](../STRETCH.md#reproduce) from the parent directory to obtain the pinned Stretch model. Keep the model, including its meshes, intact.

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
uv pip install numpy==2.5.4 mujoco-core==4.2.0 mujoco-warp==4.2.0 warp-lang==1.20.1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
revision=c78d6a1cd79bb5ead1b679610299563c1a91124a
models="../runs/stretch_mujoco-$revision/stretch_mujoco/models"
for seed in 301 302 303 304 305 306; do
    flock /tmp/rl-5090-research.lock nice -n 16 taskset -c 6 python benchmark.py "$models" --seed "$seed" --out runs/new || exit 1
done
for seed in 301 302 303 304 305 306; do
    flock /tmp/rl-5090-research.lock nice -n 16 taskset -c 6 python extend.py "$models" --seed "$seed" --out runs/new || exit 1
done
python report.py --root runs/new --out runs/new/trials.csv
python chart.py --root runs/new --out runs/new/reaching.svg
```

The measurement used one low-priority host core and an RTX 5090. Change `taskset` to an available core on another Linux host. The scripts require CUDA and refuse to overwrite an existing seed directory. For a short check, run just the first command for one seed, then pass `--initial-only --seeds 301` to the report. The follow-up requires the original seed's metrics. The full runs used the same lock as other studies and released it between jobs. Wall time starts inside the script after imports, so it excludes the wait for the lock and Python startup. Cached kernels reduce setup time. Small differences in contact solving and GPU arithmetic can affect reruns.

## What the simulator and policy do

[The scene loader](reach.py) uses the vendor's alternate `stretch_mj_3.3.0.xml` in the original table scene. The home key sets control targets. We explicitly set the starting lift to 0.68 m and the four telescope segments to 0.06 m each and match their controls. The robot, objects and free base reset to the same state for every attempt. The midpoint of the rubber tip body origins starts at approximately (−0.0214, −0.6379, 0.7946) m. World x is fixed for the goal. Goals are virtual points with no collision geometry.

Every 100 ms the actor receives the latest signed y and z errors in decimetres. The hidden layer and outputs use tanh. The policy has no biases, so reversing the error reverses the correction. The lift control is its measured position plus the first bounded action times 0.12 m. The extension control is the sum of the four measured slide positions plus the second action times 0.09 m. Reduced limits replace the two scales by 0.096 and 0.063 m. We clamp the resulting position targets to the XML control ranges. Other controls remain at home. The policy has no direct input for the command scale. The control interface itself supplies low-level joint feedback even in the frozen-error test.

The reference controller sends `tanh(2 * error_z)` and `tanh(-1.5 * error_y)` with errors in decimetres. All conditions use the same action limits. MuJoCo Warp updates on a shared CUDA stream with Torch. At each step the measured tip positions come from the start of the last 2 ms tick, so the pose sample trails the simulation clock by one tick. We accumulate overflow flags on every physics tick, then check clocks and position and velocity finiteness at the end of each rollout.

During training, independent Gaussian noise with standard deviation 0.32 is added before the final tanh. The reward for distance `d` in metres after a control is `-10*d + 0.25*exp(-d/0.035)`. PPO uses four shuffled epochs, four minibatches per epoch, a 0.2 probability-ratio clip, discount 0.97 and GAE 0.9 with zero terminal value. A separate 3→32→1 critic also sees time remaining. Adam uses learning rates 0.004 and 0.008 for the actor and critic. Evaluation uses deterministic actions. PPO and the simulator both run on CUDA. There is no surrogate training stage.

The prior lesson uses seed `s+1000`. Target learners start with seed `s`. Each learner uses its seed plus 10,000 for the goal, exploration and minibatch stream. Validation uses `s+20000` and test uses `s+30000`. The deterministic evaluations reset their own generator each time. Scratch and transfer therefore share the same goal draws and training randomness on the new task, with a fresh critic and Adam for each. The order of these two branches alternates by seed.
