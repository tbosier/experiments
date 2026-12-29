# How should related memories connect?

A short path through known links worked very well when the links were reliable. A second test asked what happens after learning a common rule. The answer depended on whether the system could still recognize when to use the old rule.

[All results](REPORT.md) · [Reader records](results/links.csv) · [Consolidation by visit](consolidation/sleep.csv) · [Restart tests](routing/routing.csv)

## 1. Following two links

Every question comes with a freshly generated memory bank. The query is an appliance key. One table links appliance keys to valve keys. Another, shuffled independently, maps valve keys to the sign of a calibration. No two batches share an identity dictionary. Each key is a noisy 16-dimensional vector. Magnitude can change without changing identity.

Two learned cross-attention layers either read all entries or restrict each read to the corresponding relation. Both variants have identical weight counts. A second switch uses raw dot products or normalized vectors on a sphere. Eight seeds each received 128 supervised updates of 256 examples. Each learned reader uses 4,104 bytes of FP32 weights. An eight-device bank occupies 1,568 raw bytes and a 32-device bank occupies 6,272. This is a controlled test of linked attention. It leaves learning the graph itself open.

| Method | Basic | 32 devices | Magnitudes shifted | Noisy keys |
|---|---:|---:|---:|---:|
| Attention over all entries | 74.72% | 66.47% | 63.68% | 70.75% |
| Restrict reads to the right relation | 86.91% | 80.11% | 67.11% | 80.13% |
| Restrict reads and normalize directions | 95.80% | 94.35% | 95.06% | 86.90% |
| Follow the nearest normalized links directly | 100% | 100% | 100% | 98.05% |

The last approach took no training. We designed the task with two known relations and meaningful directions, so this is a favorable setting for explicit retrieval. When a hidden replacement randomly flipped the answer, all methods fell to about 50%. The optional check in the raw results assumes that a physical inspection always gives the answer. It is excluded from the table.

## 2. Deciding what to integrate

In a separate experiment a linear predictor estimates a correction in mL from three device readings and a constant. We fit it on 128 source examples. Each of 12 visits contributes one measurement to a new calibration, with error of at most 0.5 mL. About 15% of devices also have a local exception of ±14 mL. We ran 12 batches of 1,024 independent histories. New test devices share the calibration and have no exceptional error. Return tests include the exceptional devices.

Here sleep means refitting the predictor offline using the accumulated records. Each fit uses a penalty of 0.3 toward the source weights. The fresh comparator uses a zero prior. A robust fit repeats the solve three more times, downweighting measurements that disagree by more than 2.5 mL. The selective variant keeps a note for every remaining mismatch above 4.5 mL. This last threshold makes the perfect return rate an expected consequence of the noise bound and the 5 mL tolerance.

The robust predictor improved from **67.19% after one visit to 96.88% after twelve** on related devices. It needed **1.86 notes** on average to cover the local exceptions. Removing lookup cut return performance from 100% to 84.77%. A simple refit from zero reached 86.04% on new devices. A simple refit from the pretrained weights reached 86.45%. That comparison leaves little evidence of a lasting advantage from the initial weights alone. The robust fit also cost more than an ordinary fit.

Each four-parameter predictor needs **16 bytes**. A possible packed note uses a four-byte local identifier and a four-byte measurement. The selective rule would then need about 31 bytes including one predictor, versus 112 bytes with 12 notes. These are deployment estimates. The checkpoint uses padded arrays. Training keeps the full twelve-example history of 240 bytes per trial plus the original weights, so this test does not demonstrate bounded training storage.

## 3. Keeping an older calibration

Replacing the source predictor hurt its old equipment. We restarted a separate process and loaded both sets of weights from disk. This costs 32 raw bytes before any notes. A supplied family cue was correct 90% of the time. When the two predictions disagreed by more than 5 mL we tried an early test with the same bounded error. In an equal mixture of old and related devices, the noisy cue alone achieved 94.71%. Adding selective tests gave **98.96% with 37.54% tested**. Checking every time achieved 100%. The disagreement rule was written by hand. On unrelated equipment the newest fit can still fail.

## Reproduce

Use the [dispenser CUDA environment](../transfer/). The reader and calibration experiments are supervised synthetic problems. Their weights do not control the robot.

```sh
OMP_NUM_THREADS=1 python links.py --out runs/new-readers
OMP_NUM_THREADS=1 python sleep.py --out runs/new-calibration
OMP_NUM_THREADS=1 python route.py --from-dir runs/new-calibration --out runs/new-restart
cd ..
python summarize.py
```

The last command rebuilds the report from the included records. [Learned readers](results/models.safetensors) and [calibrations, notes and examples](consolidation/memory.safetensors) are preserved. Numbers for the offline fits include one batch of 1,024 histories. The routing timing field covers the final choice alone after both predictions are available. It excludes physical measurement time.
