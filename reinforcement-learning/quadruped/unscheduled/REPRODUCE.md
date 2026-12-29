# Reproduce the unannounced knee test

Start in `reinforcement-learning/quadruped/unscheduled`. Keep the six original `../results/walk/{51…56}/from_mixed/160.safetensors` actors in place. The offline audit needs Python 3.12 and NumPy. Activate your Python environment first.

```sh
audit=$(mktemp -d)
nice -n 16 taskset -c 5 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 -B summarize.py --out "$audit"
for file in RESULTS.md summary.csv by_actor.csv by_onset.csv; do
  cmp "$file" "$audit/$file" || exit 1
done
```

[The audit](summarize.py) checks hashes for the actors, detector and raw test file, verifies calibration selection, regenerates all event times and extra shoves, checks every pass and fall, and reconstructs the probe decisions. Leave Python assertions enabled. The paired bootstrap uses all 46,656 ordered resamples of six actor means.

## Rerun on CUDA

The [launcher](gpu.sh) uses the active environment by default. It pins host work to CPU 5 at low priority, limits library threads and uses a shared GPU lock. The [development log](development/development.json) and [test metadata](heldout/test.json) include versions, seeds, timings, file sizes and actor checksums. Use fresh directories for both GPU commands.

```sh
work=$(mktemp -d)
./gpu.sh develop "$work/development"
./gpu.sh measure "$work/development" "$work/heldout"
nice -n 16 taskset -c 5 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 -B summarize.py --dev "$work/development" \
  --data "$work/heldout" --out "$work"
```

To test the archived detector alone, replace the first argument after `measure` with `development` and pass `--dev development` to the audit. For a quick GPU check, append `--smoke` to a separate measure command. It runs 24 calibration starts per condition on actor 51. The audit excludes smoke runs.

Before rerunning on Linux CUDA, install the [original simulation dependencies](../REPRODUCE.md#rerun-the-simulations) in one Python 3.12 environment. Set `PYTHON` to its absolute Python path, export `EXTRA_LIBS=` and choose an available `CORE`. Use that Python for the audit too. CUDA contact and training calculations can differ slightly between executions. Training split, evaluator and settings stay fixed.

## Methods and data

* [Replay](gait.py) uses the original arena with four 5 ms physics steps per command, the ordinary shove at 1.8 seconds and matched initial state, phase and disturbance within each set. A uniform hidden onset selects one of 146 commands. The extra healthy control adds ±0.65 m/s laterally. Knee strength scales the torque after clipping. Every arm runs the same graph for timing. The oracle alone receives the affected side at onset.
* [Development](develop.py) uses separate fitting and calibration sets, each with 192 starts per actor and healthy, left-off and right-off conditions. The 86 features combine 37 observations, 12 actions and 37 changes in observations. A shared 86 → 96 → 48 → 3 ELU classifier learns from healthy motion and the first 16 commands after full failure. Training uses 1,800 AdamW updates of 1,024 examples each. See [the plan](PLAN.md) for sampling and threshold selection. The cutoff is a softmax score.
* [Evaluation](measure.py) uses 512 fresh starts per actor in each of six conditions. A detector alarm can happen only once. Passive acts on that side. Probe issues front knee commands −0.6 then +0.6 with all other commands zero. A side is diagnosed if its knee velocity change during extension is below 5 rad/s and trails the other by over 2 rad/s. Otherwise the probe abstains. Ignore stays in the original frame. Retain executes the pulses then uses the detector's initial side. The `early_` arms need one vote at the same cutoff. Outcomes after the first fall cannot earn a diagnosis or a pass.
* [trials.npz](heldout/trials.npz) stores `raw[actor, arm, start, scene, field]`, shaped 6 × 10 × 512 × 6 × 17. The axis labels are in [test.json](heldout/test.json). Times count elapsed commands, with −1 for absent events. Side IDs 0, 1 and 2 mean none, left and right. Decision time records completion even for abstentions and ignored probes. A correct diagnosis needs the right side, an alarm strictly after the event and a decision before falling. The oracle acts immediately. Latency summaries use only correct decisions. The forward distance is final position or last position before a fall.
* [summary.csv](summary.csv) counts premature alarms through the onset boundary. For negative controls, any alarm is a false trigger and any declared side is a false diagnosis. [by_onset.csv](by_onset.csv) is a descriptive follow-up grouping hidden onset into three time windows. It uses all the same trials.
