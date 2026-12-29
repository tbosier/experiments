# B · Eight ticks of help

**Stop at the source screen.** The critic intervened on 1,432 of 1,536 starts, saving 53 landings and spoiling 39. Its 85.55% landing rate beat the [corrected pilot](../../lander/reliability/router.py) by 0.91 percentage points and the matched sham by 1.24. Both fell short of the [five-point requirements](PLAN.md). Prediction error also rose at every height. The critic beat the training-selected schedule by 2.47 points and lost 0.26 in calm. See [all controls and pilot scores](results/b/report.json).

## Matched branches

Each pilot from 41 through 46 flew 64 starts in each of home, wind, gravity and weak thrust, in that order. The seed is `174000000 + 10000 * (pilot - 41) + 1000 * world_index + i` with both indices starting at zero. Coast once and apply the old 16/8 correction. Count a landing only on termination with reward +100.

At each first downward crossing of 1.0, 0.6, 0.3 and 0.12 before any observed leg contact, restart the same seed for three branches. Compare all observations through the crossing and all earlier commands exactly. Subtract 0.12 from corrected vertical speed, double corrected spin, or draw a sham. The sham independently picks the input and sign once per seed and height. It adds or subtracts 0.12, or doubles or zeros spin. Positive draws repeat a real option, providing a check. Recompute commands and track their effects for up to eight ticks, ending help at contact. Resume the corrected pilot afterward.

## Held-out decisions

Each height gets a ridge regression with three outputs. Inputs are the current eight readings, smoothed horizontal and angular drift, counts of main and coast commands over the previous 16 ticks, then their separate mean vertical velocity increments. Empty means are zero. Standardize within each training fold. Minimize mean squared error plus 0.05 times the sum of squared standardized slopes per output. Leave the intercept unpenalized.

Hold one pilot and all its seeds out. The first two labels are changes in landing relative to the same unassisted start. For the waiting label, exclude the pilot being labeled as well, fit the later rules recursively on the remaining pilots and score their first selected branch on the labeled start. Waiting gains zero if no later intervention occurs. The exclusions accumulate at each recursion.

Use the first crossing where the better available prediction strictly exceeds both zero and predicted waiting gain. Brake requires at least one main and one coast sample. No history refits on just eight readings and removes that requirement. No waiting ignores the third output. The sham follows the full critic's timing, including abstentions. For the fixed schedule choose the highest training landing count among all eight height and option pairs, breaking ties by higher altitude then brake. Missing decisions keep baseline outcomes. Score both immediate gain predictions at every available crossing against training means by height and option. Pooled MSE was 0.062973 against 0.062329.

## Replay

Run from this directory. The audit needs only NumPy. It checks the raw checksum, row identities, episode accounting and duplicate branches, then refits and checks saved coefficients, decisions and scores. Prefix comparisons happen during collection. The archive omits full trajectories.

```sh
python rescue.py --audit --out results/b
```

For new data use `python rescue.py --root actors --out results/b-new` with the [flight dependencies](../../requirements.txt) and [flights.py](../../lander/reliability/flights.py) alongside the script or in the repository. The default root is `../../lander/adaptation/results`. To split the four-worker collection from fitting, add `--collect-only`, then run with the same output directory and `--fit`.

* [run.json](results/b/run.json) gives hashes, versions, counts and collection seconds. [report.json](results/b/report.json) gives fitting seconds and gate decisions.
* `raw.npz` has one row per start in pilot, world, seed order. Columns of `at` (zero-based tick, −1 absent), `x` (features) and `sham` (signed 1 for brake, 2 for spin) follow descending height. In `end`, `steps` and `helped`, arm 0 is baseline, then brake, spin and sham repeat for each height. End codes 0 through 4 mean absent, landing, impact, escape and timeout.
* `fit.npz` stores one chosen arm per method and start. `weights` and `short` index held pilot, height, raw feature with bias last, then brake, spin and wait. `constant` stores training means.

The Mac collected the data before offline scoring was added. To reconstruct the measured script byte for byte, remove the scoring functions and the four lint annotations. The first loop pass assigns the previous observation before the second pass reads it.

```python
import hashlib
import json
import re
from pathlib import Path

s = Path("rescue.py").read_text()
collector = s[: s.index("def ridge(")] + s[s.index("def main(") :]
source = re.sub(r"  # noqa: \w+", "", collector).encode()
run = json.loads(Path("results/b/run.json").read_text())
assert hashlib.sha256(source).hexdigest() == run["script_sha256"]
```
