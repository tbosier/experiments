# Learning town eleven without revisiting towns one through ten

[Interpretation and reproduction](README.md) · [All scores and timings](scores.csv) · [Checkpoint inventory](checkpoints.csv)

## What was already paid for?

Each starting network learned all ten towns together over 27 PPO updates and 19,200 actions. One independently trained actor per seed. The old score uses exactly the same trips as the retention test. File size includes a 7,856-byte rehearsal table and the safetensors header.

| Hidden width | Seeds | Policy bytes | File bytes | Old success | Train ms | Load and check file ms |
|---|---:|---:|---:|---:|---:|---:|
| 64 | 24 | 30,224 | 38,552 | 98.46% | 282.56 | 0.51 |
| 249 | 24 | 301,804 | 310,140 | 97.22% | 285.57 | 0.81 |

The archive lists 720 checkpoint files totaling 125,657,760 bytes across all sizes, seeds, variants and stages. This includes saved training notes, model copies and headers. Each row below reports only the learned values used by one deployed policy.

## Reading the comparisons

Each PPO update uses 96 trips, 960 actions and three optimizer steps. Stop when 256 validation trips in town eleven reach 80%, after at least one update. Charge failures at the 32-update limit. Each test uses 512 separate trips per town. Test results never select a checkpoint.

Train time includes PPO and any new teacher construction and replay. Checks are separate. Times exclude loading, generating common draws, final testing and saving. Old is mean success over the original ten towns. New is town eleven. Pass 11 counts seeds reaching 80% on the new test. Pass all requires 80% in each of the eleven towns simultaneously.

Scratch uses only the new town. Its old score measures incidental transfer. Keeping the old actor separately would double policy storage and require a selection rule. The frozen method adds ten FP32 entries to the old network. Absorbing those entries leaves one network with no lookup.

## New ferry, familiar challenges, width 64

Before practice the saved network scored 38.56% in town eleven. Averages over 24 paired seeds.

| Method | Policy B | PPO updates | Actions | Offline steps | Train ms | Check ms | New | Old | Pass 11 | Pass all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch on 11 | 30,224 | 17.50 | 16,800 | 0 | 148.24 | 31.79 | 98.23% | 47.24% | 24/24 | 0/24 |
| Fine-tune | 30,224 | 2.29 | 2,200 | 0 | 20.98 | 4.45 | 98.55% | 98.99% | 24/24 | 23/24 |
| Fine-tune + 16 | 30,224 | 2.29 | 2,200 | 16 | 39.13 | 4.45 | 98.80% | 99.37% | 24/24 | 24/24 |
| Frozen + cues | 30,264 | 1.00 | 960 | 0 | 6.17 | 1.55 | 97.30% | 98.46% | 24/24 | 24/24 |
| Absorb cues, 16 | 30,224 | 1.00 | 960 | 16 | 28.19 | 1.55 | 94.07% | 96.74% | 23/24 | 20/24 |
| Absorb cues, 64 | 30,224 | 1.00 | 960 | 64 | 74.23 | 1.55 | 97.45% | 98.56% | 24/24 | 24/24 |
| Absorb cues, 128 | 30,224 | 1.00 | 960 | 128 | 146.27 | 1.55 | 97.22% | 98.44% | 24/24 | 24/24 |
| Absorb cues, 256 | 30,224 | 1.00 | 960 | 256 | 279.03 | 1.55 | 97.29% | 98.47% | 24/24 | 24/24 |

Scratch time divided by fine-tuning time was 7.07× [4.62, 10.91]. The 95% interval resamples paired seeds 10,000 times.

## New ferry, familiar challenges, width 249

Before practice the saved network scored 32.30% in town eleven. Averages over 24 paired seeds.

| Method | Policy B | PPO updates | Actions | Offline steps | Train ms | Check ms | New | Old | Pass 11 | Pass all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch on 11 | 301,804 | 9.33 | 8,960 | 0 | 76.59 | 16.20 | 95.53% | 44.83% | 24/24 | 0/24 |
| Fine-tune | 301,804 | 1.88 | 1,800 | 0 | 16.04 | 3.42 | 96.07% | 95.42% | 24/24 | 17/24 |
| Fine-tune + 16 | 301,804 | 1.88 | 1,800 | 16 | 34.38 | 3.42 | 96.04% | 98.08% | 23/24 | 20/24 |
| Frozen + cues | 301,844 | 1.00 | 960 | 0 | 6.10 | 1.64 | 96.66% | 97.22% | 24/24 | 21/24 |
| Absorb cues, 16 | 301,804 | 1.00 | 960 | 16 | 28.97 | 1.64 | 94.84% | 96.17% | 23/24 | 21/24 |
| Absorb cues, 64 | 301,804 | 1.00 | 960 | 64 | 71.09 | 1.64 | 96.60% | 97.18% | 24/24 | 21/24 |
| Absorb cues, 128 | 301,804 | 1.00 | 960 | 128 | 151.05 | 1.64 | 96.59% | 97.17% | 24/24 | 21/24 |
| Absorb cues, 256 | 301,804 | 1.00 | 960 | 256 | 283.17 | 1.64 | 96.65% | 97.21% | 24/24 | 21/24 |

Scratch time divided by fine-tuning time was 4.78× [3.45, 6.72]. The 95% interval resamples paired seeds 10,000 times.

## New ferry and a reversed permit, width 64

Before practice the saved network scored 0.51% in town eleven. Averages over 24 paired seeds.

| Method | Policy B | PPO updates | Actions | Offline steps | Train ms | Check ms | New | Old | Pass 11 | Pass all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch on 11 | 30,224 | 16.62 | 15,960 | 0 | 138.56 | 29.58 | 96.70% | 18.26% | 24/24 | 0/24 |
| Fine-tune | 30,224 | 32.00 | 30,720 | 0 | 276.31 | 58.62 | 50.35% | 65.49% | 0/24 | 0/24 |
| Fine-tune + 16 | 30,224 | 32.00 | 30,720 | 16 | 295.06 | 58.62 | 50.11% | 96.36% | 0/24 | 0/24 |
| Frozen + cues | 30,264 | 1.00 | 960 | 0 | 6.05 | 1.51 | 96.91% | 98.46% | 24/24 | 24/24 |
| Absorb cues, 16 | 30,224 | 1.00 | 960 | 16 | 28.78 | 1.51 | 30.20% | 90.77% | 0/24 | 0/24 |
| Absorb cues, 64 | 30,224 | 1.00 | 960 | 64 | 71.53 | 1.51 | 89.81% | 65.67% | 22/24 | 1/24 |
| Absorb cues, 128 | 30,224 | 1.00 | 960 | 128 | 150.28 | 1.51 | 95.67% | 92.75% | 23/24 | 20/24 |
| Absorb cues, 256 | 30,224 | 1.00 | 960 | 256 | 278.98 | 1.51 | 96.85% | 98.45% | 24/24 | 24/24 |

Fine-tuning missed the validation target in 24 of 24 runs. A capped time includes failed attempts.

## New ferry and a reversed permit, width 249

Before practice the saved network scored 0.78% in town eleven. Averages over 24 paired seeds.

| Method | Policy B | PPO updates | Actions | Offline steps | Train ms | Check ms | New | Old | Pass 11 | Pass all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch on 11 | 301,804 | 8.92 | 8,560 | 0 | 79.57 | 16.80 | 96.35% | 18.48% | 24/24 | 0/24 |
| Fine-tune | 301,804 | 32.00 | 30,720 | 0 | 274.01 | 58.62 | 50.11% | 56.59% | 0/24 | 0/24 |
| Fine-tune + 16 | 301,804 | 32.00 | 30,720 | 16 | 292.24 | 58.62 | 49.26% | 96.67% | 0/24 | 0/24 |
| Frozen + cues | 301,844 | 1.00 | 960 | 0 | 5.84 | 1.49 | 96.27% | 97.22% | 24/24 | 21/24 |
| Absorb cues, 16 | 301,804 | 1.00 | 960 | 16 | 28.20 | 1.49 | 46.25% | 76.64% | 0/24 | 0/24 |
| Absorb cues, 64 | 301,804 | 1.00 | 960 | 64 | 71.89 | 1.49 | 91.35% | 82.56% | 20/24 | 9/24 |
| Absorb cues, 128 | 301,804 | 1.00 | 960 | 128 | 151.99 | 1.49 | 96.25% | 96.93% | 24/24 | 21/24 |
| Absorb cues, 256 | 301,804 | 1.00 | 960 | 256 | 286.85 | 1.49 | 96.26% | 97.21% | 24/24 | 21/24 |

Fine-tuning missed the validation target in 24 of 24 runs. A capped time includes failed attempts.
