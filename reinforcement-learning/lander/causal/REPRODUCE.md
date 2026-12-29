# Reproduce the engine-effect comparison

Run these commands in `reinforcement-learning/lander/causal` inside a clone of the repository. The lesson design, policies, trial records and per-flight test scores are tracked in Git. No API key or extra weights download is needed.

## Rebuild the report without training

Use a fresh Python 3.12 environment. The report uses NumPy and safetensors and runs without a GPU.

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install numpy==2.5.4 safetensors==0.8.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python report.py --out runs/rebuilt
for file in REPORT.md comparison.svg *.csv; do
    cmp "$file" "runs/rebuilt/$file" || exit 1
done
```

[Analysis code](tables.py) checks the archive manifest, policy sources, initial scores, validation and stopping rules, action counts, and deployed model sizes. The table of [paired differences](differences.csv) contains both the capped comparison and the conditional comparison on pairs where both methods passed. Each bootstrap draw samples whole training pairs with replacement. The 50 common test starts are repeated measurements within a seed.

## Verify the CUDA policies

The recorded environment used Python 3.12, PyTorch 2.14.1 with CUDA 13.0, Gymnasium 1.2.3, Box2D 2.3.10 and one RTX 5090. Continue in the same shell.

```sh
uv pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
uv pip install -r ../../requirements.txt
export PYGAME_HIDE_SUPPORT_PROMPT=1 PYTHONPATH=../../src
python check.py
```

The checks recover known engine effects on randomized synthetic transitions, test that a lane's predictions exclude its own fold, and verify a policy gradient identity. They replay control scores at updates 0, 12 and 24 and reconstruct both fused checkpoints. For an optional replay of the new final game policies, run `nice -n 16 python check.py --landing`. Gymnasium requires host-side Box2D physics. All new policy training, lesson simulation and effect fitting require CUDA. The experiment used one low-priority host core for the serial driver.

## Retrain

Start with a fresh `runs/main` directory. Completed trials are cached. Use the same software and GPU for all methods. The archived comparison used ordinary scratch pilots from [the earlier benchmark](../return/DESIGN.md). To do the same on matching hardware, skip the first command. To measure your own baseline, keep it. The scripts automatically use `runs/main/baseline` when present.

```sh
nice -n 16 python ../../src/lander_return.py runs/main/baseline --device cuda --arms scratch
nice -n 16 python childhood.py
nice -n 16 python landing.py
nice -n 16 python fine.py
nice -n 16 python holdout.py
python check.py --root runs/main
python report.py --root runs/main --out runs/retrained
```

The [landing driver](landing.py) runs both adaptation methods after both lesson types. If a pilot passes with zero training, both methods share the same weights and test scores. The `source` column of [trials.csv](trials.csv) identifies the actual saved directory. Scratch runs use the earlier benchmark's file naming convention. New runs save a policy every eight updates and record its filename in `result.json`. The final active policy is the last entry of `curve`. The landing test for a new run is the top-level `test` field.

[Fine replay](fine.py) repeats the same training with denser scoring. It checks the original seven sets of weights and scores for exact agreement before saving the per-update scores. [Follow-up](holdout.py) uses 16 new paired seeds and a disjoint set of starts. Its two policies can be reconstructed with `childhood.combine(folder, 3)` and `childhood.combine(folder, 6)`. Timing excludes these extra evaluations. Different devices, library builds or background activity can affect replay and timing.

## What transfers

The [saved curriculum](../curriculum.json) fixes the observation masks, reward functions and logit scales for both algorithms. Each specialist has two 32-unit tanh layers. [Fusion](../../src/lander_drills.py) puts the steering and throttle weights in separate blocks of a 64-unit pilot, subtracts each specialist’s coast logit from its engine logits and applies the saved scales. PPO can adjust all weights after fusion, including the initially zero cross-connections. Landing starts with a fresh critic and optimizer.

## What “effect” means

1. The behavior policy draws an action with known probabilities. For each non-coast action, use its indicator minus its probability as a regressor. Estimate changes in horizontal velocity, vertical velocity and spin on airborne, near-upright pre-action states. Use only the observations available in that lesson. Fit ridge regression with an intercept and the first six state components for drift. The coefficients summarize immediate engine responses relative to coasting.
2. Use normalized responses and their magnitudes to predict standardized advantage from the state and action. Fit on even simulation lanes and predict on odd lanes, and vice versa. Clip predictions to [−2, 2] then center across actions under the behavior policy. This uses only the transitions collected for PPO.
3. In the [PPO objective](effects.py), subtract the chosen action's prediction from its estimated advantage. Add back a sum of predicted terms over all actions weighted by the old policy. Apply PPO clipping separately to each term. Under fixed predictions at the behavior policy the expected first derivative agrees with ordinary PPO. Finite batches, shared advantage normalization, fitted responses and later clipped updates can change the result.

The estimator uses specified physical outcomes and the randomized action mechanism. It estimates local responses under the states the pilot visited. It does not identify a full causal graph or generate counterfactual simulator trajectories. Each rollout fits a new adjustment. Deployment requires only the final policy.

## Data index

- [Trials](trials.csv) and [validation curves](curves.csv) record actions, updates, clocks, scores and stopping points.
- [Drill outcomes](drills.csv) and [curves](drill_curves.csv) compare time to 90% of the improvement from each initial policy to the final ordinary specialist.
- [Engine responses](responses.csv) use local action IDs. Steering actions 1 and 2 correspond to game actions 1 and 3. Throttle action 1 corresponds to game action 2.
- [New pilots](holdout.csv) and [paired differences](holdout_differences.csv) cover the fixed-budget follow-up with zero landing training.
- [Archive manifest](results/hashes.json) covers all new raw files. [Scratch policies](../return/) use folders `scratch-41` through `scratch-46`.
