# Reusing a notebook

From the [reinforcement-learning folder](../../#quick-start), install the project dependencies with a CUDA-enabled PyTorch build. The recorded runs used PyTorch 2.14.1 with CUDA 13.0 on an RTX 5090. No model API calls are needed.

## Rebuild a single pilot

The smallest example uses pilot 201 and 16 selected landing situations. It takes two commands.

```sh
python src/selection_one.py extract runs/example --seed 201 --notes 16
nice -n 15 python src/selection_one.py rehearse runs/example --steps 512
```

The first command creates a new folder. It writes a 384-byte FP16 notebook (464 bytes including the safetensors header), the flight-trained student, its frozen flight teacher and a JSON description. The second [command](../../src/selection_one.py) reads just that folder and writes a 20,500-byte student plus file header. It needs no original landing policy, Box2D rollouts or release archive. Its 512 updates follow the same schedule as the first 512 of 3,072. It can also stop at 64 or 3,072.

Use `--method uniform --draw 0` for the first random notebook, `--method coverage` for representative examples or `--method weighted` for the default. The `--notes` options are 16 and 64. The `--history` options are `former` and `flight`. Some extra combinations can be run locally beyond those we tested. GPU kernels and batch shapes can change floating point results. Compare behavior when changing hardware.

## Inspect the archive

Open [explorer.html](explorer.html) from the local checkout in a browser. It embeds the selected examples and measured outcomes. Changing the view does not retrain the students.

The [inventory](checkpoints.csv) includes file sizes, raw tensor sizes and hashes. All notebooks and starting pilots are in the repository. If you want every intermediate student in the two large comparisons, also download [rl-notebooks.zip](https://github.com/tbosier/experiments/releases/download/rl-notebooks-v1/rl-notebooks.zip) and run

```sh
python checkpoints.py /path/to/rl-notebooks.zip
```

This checks the archive against [the catalog](../../checkpoints.json) and leaves existing checkpoints alone. In [scores.csv](scores.csv), the `file` column is relative to this folder and the `index` column selects one network from that file. To load the exact former lander from the preceding example after importing the archive, use

```python
import csv
from pathlib import Path
from safetensors.torch import load_file

root = Path("lander/selection")
with (root / "scores.csv").open() as f:
    trial = next(row for row in csv.DictReader(f)
                 if row["split"] == "confirm" and row["seed"] == "201"
                 and row["history"] == "former" and row["source"] == "real"
                 and row["method"] == "weighted" and row["notes"] == "16"
                 and row["steps"] == "512")
i = int(trial["index"])
weights = {k: v[i:i + 1] for k, v in load_file(root / trial["file"]).items()}
```

The shared model uses the [output and tagged helpers](../../src/relay_sleep.py). Each per-seed `scores.npz` has one row per stored actor. The landing array contains return, number of actions and the landing indicator, in that order, for 100 test starts then 32 validation starts. The flight array has the number of beacons reached on each route. For the separate-policy reference, the landing slice is padded with zeros and flight results come from [the compact actor](prep/tiny.safetensors). The checkpoints store policies for use with new optimizers. They omit in-progress simulator state and optimizer moments.

## Repeat the study

```sh
nice -n 15 python run.py notebooks --device cuda
```

This regenerates the [six-notebook comparison](../../src/selection_replay.py), the [selection screen](../../src/selection_pick.py), [fresh policies](../../src/selection_prepare.py), [offline training](../../src/selection_train.py), [references](../../src/selection_reference.py), [intermediate checks](../../src/selection_curve.py), [evaluation](../../src/selection_eval.py) and reports in a fresh folder. It is a long run. Box2D uses one low-priority CPU process when launched as above. Each CUDA training stage is separate. The earlier six notebooks and teacher slices are bundled.

If a long evaluation stops, run `nice -n 15 python src/selection_eval.py runs/YOUR_RUN/confirm` with your run path and the affected split (`archived`, `screen`, `confirm`, `reference`, `archived_mid` or `confirm_mid`). Reuse the same inputs and settings. It checks the actor hash and test starts before resuming at the first missing evaluation. The remaining stages are listed in [run.py](../../run.py).

To rebuild the tables, paired intervals, figure and offline viewer from the included measurements without running any agents, use

```sh
python run.py reports
```
