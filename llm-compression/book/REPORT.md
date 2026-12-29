# Does WikiText practice save training on a novel?

[Design and interpretation](README.md) · [Scores](scores.csv) · [Validation](validation.csv) · [Closer look at steps 64–96](steps.csv)

![Book learning curves and test scores on both datasets](comparison.png)

All runs start with the same pretrained SmolLM2-135M. Each book run sees 520,455 next-token targets in order. Book 11 supplies 69,615 validation targets. Books 12–15 supply 118,830 final test targets. The WikiText column uses the official WikiText-2 test split. Lower perplexity and higher top-1 accuracy are better.

## Before the book

| Start | Prior updates | Seconds | Book perplexity | Book accuracy | WikiText perplexity | WikiText accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Original | 0 | 0.00 | 26.543 | 37.15% | 26.149 | 40.06% |
| Rolling WikiText | 605 | 68.84 | 29.125 | 35.55% | 18.077 | 44.17% |
| Continuous WikiText | 605 | 48.32 | 29.491 | 35.36% | 17.277 | 44.81% |

## After one pass through Books 1–10

| Start | Book method | Extra MB | Train s | Pack s | Book s | Both stages s | Book perplexity | Book accuracy | WikiText perplexity | WikiText accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | Ordinary | 212.337 | 9.55 | 0.00 | 9.55 | 9.55 | 22.661 | 39.08% | 27.476 | 39.35% |
| Rolling WikiText | Ordinary | 212.337 | 8.40 | 0.00 | 8.40 | 77.23 | 22.645 | 39.08% | 19.160 | 43.40% |
| Continuous WikiText | Ordinary | 212.337 | 8.79 | 0.00 | 8.79 | 57.12 | 22.601 | 39.12% | 18.434 | 43.89% |
| Original | Recompress | 2.442 | 8.51 | 18.67 | 27.19 | 27.19 | 23.853 | 38.25% | 27.052 | 39.53% |
| Rolling WikiText | Recompress | 2.442 | 9.03 | 19.14 | 28.18 | 97.01 | 25.331 | 37.56% | 18.804 | 43.57% |
| Continuous WikiText | Recompress | 2.442 | 8.52 | 18.71 | 27.23 | 75.55 | 25.198 | 37.65% | 19.382 | 43.03% |
| Rolling WikiText | Reset only | 212.337 | 8.45 | 0.00 | 8.45 | 77.29 | 22.696 | 39.10% | 19.065 | 43.45% |
| Rolling WikiText | Second patch | 4.884 | 8.10 | 17.75 | 25.85 | 94.68 | 23.827 | 38.30% | 18.878 | 43.58% |
| Original | Train factors | 2.442 | 14.57 | 0.04 | 14.60 | 14.60 | 23.601 | 38.39% | 27.709 | 39.22% |
| Rolling WikiText | Train factors | 2.442 | 14.62 | 0.04 | 14.66 | 83.49 | 23.845 | 38.26% | 20.851 | 41.68% |

All methods use 128 book updates. The first six rows form the main comparison. The last four are follow-ups. Times on NVIDIA GeForce RTX 5090 exclude loading, validation and test scoring. Both stages include the preceding WikiText pass if used. The 269.03 MB starting model is shared. Extra MB count FP16 factors without headers or the estimated cost of exporting all trained differences in FP16. Ordinary and reset-only scores use the FP32 master weights with GPU autocast.

## How many steps to comparable performance?

Use the original model’s ordinary book run as a reference. Its validation perplexity fell from 26.066 to 22.444. A 50% share of this drop in mean log loss corresponds to perplexity 24.187. A 90% share corresponds to 22.782. All rows use the same two thresholds. The first check at or below the threshold counts. A dash means it was never reached at a scheduled check.

| Start | Book method | Steps to 50% | Steps to 90% |
|---|---|---:|---:|
| Original | Ordinary | 32 | 96 |
| Rolling WikiText | Ordinary | 32 | 80 |
| Continuous WikiText | Ordinary | 32 | 80 |
| Original | Recompress | 64 | — |
| Rolling WikiText | Recompress | — | — |
| Continuous WikiText | Recompress | — | — |
| Rolling WikiText | Reset only | 32 | 96 |
| Rolling WikiText | Second patch | 64 | — |
| Original | Train factors | 64 | — |
| Rolling WikiText | Train factors | 64 | — |

The table above checks every 16 steps, after any compression. This spacing can exaggerate small differences. We replayed the ordinary runs with a warm GPU, measured every step from 64 through 96, and checked that training losses and overlapping validation scores matched the original trajectories. Times below come from the replay. Each earlier checkpoint through step 64 was above the 90% threshold.

| Ordinary book training from | First step at 90% in this interval | Book seconds | Steps including WikiText | Seconds including WikiText |
|---|---:|---:|---:|---:|
| Original | 83 | 5.35 | 83 | 5.35 |
| Rolling WikiText | 78 | 5.03 | 683 | 73.87 |
| Continuous WikiText | 75 | 4.84 | 680 | 53.17 |

## How large are the differences?

Positive values mean the first method made worse predictions. These paired 95% intervals resample contiguous groups of 16 test windows 10,000 times. They reflect passage variation within each test set. Training order, hardware, other novels and model families can add further uncertainty.

| First minus second | Book loss, nats per token | WikiText loss, nats per token |
|---|---:|---:|
| Rolling WikiText / ordinary vs Original / ordinary | -0.0007 [-0.0022, +0.0007] | -0.3605 [-0.3750, -0.3467] |
| Continuous WikiText / ordinary vs Original / ordinary | -0.0026 [-0.0046, -0.0008] | -0.3991 [-0.4167, -0.3828] |
| Rolling WikiText / recompress vs Original / recompress | +0.0601 [+0.0540, +0.0663] | -0.3637 [-0.3779, -0.3501] |
| Rolling WikiText / recompress vs Rolling WikiText / ordinary | +0.1121 [+0.0999, +0.1244] | -0.0188 [-0.0201, -0.0175] |
| Rolling WikiText / reset only vs Rolling WikiText / ordinary | +0.0023 [+0.0014, +0.0030] | -0.0050 [-0.0053, -0.0046] |
| Rolling WikiText / second patch vs Rolling WikiText / recompress | -0.0612 [-0.0685, -0.0540] | +0.0040 [+0.0032, +0.0047] |
| Rolling WikiText / train factors vs Rolling WikiText / recompress | -0.0604 [-0.0658, -0.0550] | +0.1033 [+0.0999, +0.1067] |
| Rolling WikiText / train factors vs Original / train factors | +0.0103 [+0.0089, +0.0118] | -0.2844 [-0.2991, -0.2706] |

## If I keep only one version

Both runs started book training from the rolling WikiText patch. We saved all parameters together in BF16, read them back into the same evaluation setup and rescored both tests. Actual file bytes include the safetensors header and exclude the tokenizer and configuration. Each file stands alone without the original weights or a patch.

| Book method | Weight bytes | File bytes | Book perplexity | WikiText perplexity |
|---|---:|---:|---:|---:|
| Ordinary | 269,030,016 | 269,060,568 | 22.645 | 19.160 |
| Recompress | 269,030,016 | 269,060,568 | 25.331 | 18.804 |
