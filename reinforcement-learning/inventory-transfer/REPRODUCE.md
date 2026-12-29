# Reproduce inventory transfer

Work in `reinforcement-learning/inventory-transfer`. The study is self-contained apart from Python dependencies. The public generator creates every business from seeds. The [primary plan](PLAN.md) uses 16 paired seeds. [Service across individual networks](SERVICE.md) is exploratory.

## Read the measurements

Python 3.12 and NumPy 2.5.4 are enough to check the archived SHA-256 digests and regenerate the tables and offline viewer.

```sh
python report.py --out runs/rebuilt
diff -u REPORT.md runs/rebuilt/REPORT.md
```

Open [explorer.html](explorer.html) in a browser. Choose a training seed and a spending limit. The first section measures the first combined pass. The second examines a separate selection using all saved checkpoints.

## Replay or retrain on CUDA

The recorded setup was Linux, CUDA 13, JAX 0.11.2 and an RTX 5090. The scripts refuse CPU training.

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r ../unlock-pickup/requirements.txt
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$PWD/runs/jax-cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python verify.py
```

This replays 2,912 conventional rule settings, every validation checkpoint, selected test outcomes, the earlier-size retests and the service follow-up. It compares the saved optimizer counts and weights and checks inventory conservation on the first seed. Exact floating-point equality is sensitive to JAX version and hardware.

To repeat the experiment use a fresh `runs/main` directory. The scripts reuse completed training paths after verifying saved hashes. Use a new directory for different settings. The final verification writes the additional service dataset once.

```sh
python reference.py
python study.py
python verify.py --root runs/main --create
python report.py --root runs/main --out runs/new-report
```

## Model and simulator

A product at a location gets a stock target equal to expected demand over lead time plus one review day, a safety multiplier times estimated uncertainty and a shared seasonal adjustment. At the hub, the model can add up to eight days of mean demand on sale day. A shared 18 → 32 → 32 → 2 network maps location, product, lane, price and backup-route features to those two bounded quantities. A common controller requests the positive difference between target and inventory position, including outstanding shipments. The optimizer is Adam, step size 0.008, global gradient norm clipped at 0.5. The objective per business is operating spend plus 42 per lost unit and 9 per late unit, divided by demand. Validation and test spend exclude both penalties.

A daily step receives due deliveries, orders from the supplier, rations warehouse requests proportionally to available hub stock, assigns sampled lead times and processes customer demand. Two waves of customers deplete their local stock and request any shortage from an eligible backup in the other wave. Each wave uses a one-to-one matching that allows parallel fulfillment. The second wave sees the first wave’s consumption. Unfilled demand is lost. Normal local delivery takes one day. Backup shipments take two to four days and count as late beyond the customer's individual promise. Quantities are continuous. A smooth purchase fee approximates a fixed fee per nonempty order. The first 14 days build inventory from common starting stock. There is no terminal credit for leftover purchases.

Weekly demand is multiplied by bounded independent noise and intermittent tripling, normalized to preserve its mean before randomized rounding. A lead time has a nominal duration and a chance of additional delay. No future realizations are available to the policy. Every condition uses the same random streams for large-network training and the same fixed business panels. A different shape changes which random draws a small lesson sees.

## Files

- [design.py](design.py) defines sizes, seed lists and thresholds. [market.py](market.py) contains draws and inventory accounting. [learner.py](learner.py) implements the network and gradients.
- [rules.npz](results/rules.npz) holds the validation grid, both panel totals for every setting, and test ledgers. Each row of the grid specifies hub and regional safety multipliers, additional days of stock on sale days and the adjustment for backup eligibility. The conventional family fixes that last term to zero. The expanded family also tries nonzero adjustments.
- Each `results/SEED/ARM` has `path.safetensors` with every fourth update including zero, `end.msgpack` for optimizer and weights, an optional `lesson.msgpack`, and `record.json` with stopping indices, times and checksums. Load a chosen policy using `{k: v[index] for k, v in safetensors.numpy.load_file(path).items()}`. The selected index is the update number divided by four.
- In `raw.npz`, validation has axes checkpoint, panel, metric. Arrays prefixed by `test_` and `old_` are per business. The metric order is [design.METRICS](design.py). The training and lesson arrays prepend objective and gradient norm. Seconds record the duration of each block. Elapsed time accumulates the entire validation and training loop. The warm timing excludes model setup, test scoring, saving and rule calibration.
- [coverage.npz](results/coverage.npz) stores per-candidate validation pass counts and the three newly tested spending levels for each policy. The reported rates pool demand within each policy then average across seeds. The business coverage metric weights every business equally. [hashes.json](results/hashes.json) covers the published data. Bootstrap intervals resample paired seeds, conditioning on this generator and the common panels.
