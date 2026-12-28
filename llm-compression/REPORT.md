# What survives after compressing a language-model update?

[Setup and interpretation](README.md) · [Eight-chunk experiment](chain/REPORT.md) · [Scores](scores.csv)

![Share of the test-loss improvement by update size](comparison.png)

The main comparison stores one extra set of changes to an existing model. Ranks apply separately to each matrix. Perplexity is the exponential of mean negative log probability. Lower values mean better predictions. The improvement kept is the reduction in mean log loss relative to the original, divided by the improvement from storing every change. It is not a percentage of all the knowledge in a model.

## SmolLM2-135M

3 training order(s), 210 matrices, 106,168,320 updated parameters. The original model contains 269.03 MB of BF16 parameters. Training took 49.3 s per pass on average. Computing the singular directions for the changes took 10.2 s on CPU. These exclude evaluation, loading and serialization.

| Update | Extra MB | Dense update / stored bytes | Perplexity ↓ | Top-1 accuracy | Loss improvement kept | Squared change kept | Python perplexity ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 0.000 | — | 26.149 | 40.06% | 0.0% | — | 8.414 |
| All changes | 212.337 | 1.0× | 17.120 | 44.95% | 100.0% | — | 9.147 |
| Rank 1 | 0.611 | 347.8× | 21.203 | 42.02% | 49.5% | 20.6% | 8.805 |
| Rank 4 | 2.442 | 86.9× | 18.521 | 43.64% | 81.4% | 41.3% | 8.932 |
| Rank 16 | 9.769 | 21.7× | 17.560 | 44.51% | 94.0% | 60.9% | 9.083 |
| Rank 64 | 39.076 | 5.4× | 17.273 | 44.79% | 97.9% | 77.9% | 9.122 |
| Rank 128 | 78.152 | 2.7× | 17.197 | 44.86% | 98.9% | 86.6% | 9.132 |
| Rank 4 shuffled | 2.442 | 86.9× | 26.146 | 40.04% | 0.0% | — | — |
| Train rank 4 directly | 2.442 | 86.9× | 17.215 | 44.79% | 98.7% | — | 9.746 |

Each score covers 300,645 WikiText-2 test predictions. The Python check used 59,925 predictions from four CPython 3.12.14 modules. Removing the patch restored the original weights. Training directly at rank four was tried once on 135M, with a separate learning rate and the same training token order as seed 73.

### Difference from the full update

Positive values mean higher loss in nats per prediction. Intervals are conditional on the trained weights. The direct training comparison uses the paired dense run for seed 73.

| Update | Mean extra loss and 95% paired interval |
|---|---:|
| Original | +0.4235 [+0.4064, +0.4420] |
| Rank 1 | +0.2139 [+0.2041, +0.2243] |
| Rank 4 | +0.0786 [+0.0730, +0.0847] |
| Rank 16 | +0.0253 [+0.0227, +0.0283] |
| Rank 64 | +0.0089 [+0.0077, +0.0101] |
| Rank 128 | +0.0045 [+0.0038, +0.0052] |
| Rank 4 shuffled | +0.4234 [+0.4063, +0.4419] |
| Train rank 4 directly | +0.0057 [+0.0035, +0.0083] |

### What if we replace the original matrices?

Here the pretrained attention and feed-forward matrices themselves are truncated. The embedding table and normalizations remain intact. The totals include them. This control received no retraining.

| Model | Total MB | Perplexity ↓ | Top-1 accuracy |
|---|---:|---:|---:|
| Original | 269.03 | 26.15 | 40.062% |
| Rank 16 | 66.46 | 88,722,816 | 0.012% |
| Rank 64 | 95.77 | 219,616,889 | 0.033% |
| Rank 128 | 134.85 | 10,822,559 | 0.103% |

## SmolLM2-360M

1 training order(s), 224 matrices, 314,572,800 updated parameters. The original model contains 723.64 MB of BF16 parameters. Training took 75.1 s per pass on average. Computing the singular directions for the changes took 45.2 s on CPU. These exclude evaluation, loading and serialization.

| Update | Extra MB | Dense update / stored bytes | Perplexity ↓ | Top-1 accuracy | Loss improvement kept | Squared change kept | Python perplexity ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 0.000 | — | 19.176 | 43.64% | 0.0% | — | 6.195 |
| All changes | 629.146 | 1.0× | 13.049 | 48.19% | 100.0% | — | 6.585 |
| Rank 1 | 1.085 | 579.6× | 15.842 | 45.15% | 49.6% | 17.9% | 6.376 |
| Rank 4 | 4.342 | 144.9× | 13.837 | 47.10% | 84.8% | 35.0% | 6.448 |
| Rank 16 | 17.367 | 36.2× | 13.322 | 47.79% | 94.6% | 51.3% | 6.526 |
| Rank 64 | 69.468 | 9.1× | 13.162 | 48.01% | 97.8% | 67.1% | 6.560 |
| Rank 128 | 138.936 | 4.5× | 13.116 | 48.07% | 98.7% | 76.5% | 6.570 |
| Rank 4 shuffled | 4.342 | 144.9× | 19.188 | 43.66% | -0.2% | — | — |

Each score covers 300,645 WikiText-2 test predictions. The Python check used 59,925 predictions from four CPython 3.12.14 modules. Removing the patch restored the original weights. Training directly at rank four was tried once on 135M, with a separate learning rate and the same training token order as seed 73.

### Difference from the full update

Positive values mean higher loss in nats per prediction. Intervals are conditional on the trained weights. The direct training comparison uses the paired dense run for seed 73.

| Update | Mean extra loss and 95% paired interval |
|---|---:|
| Original | +0.3850 [+0.3689, +0.4025] |
| Rank 1 | +0.1939 [+0.1831, +0.2057] |
| Rank 4 | +0.0586 [+0.0535, +0.0641] |
| Rank 16 | +0.0207 [+0.0180, +0.0238] |
| Rank 64 | +0.0087 [+0.0073, +0.0102] |
| Rank 128 | +0.0051 [+0.0042, +0.0061] |
| Rank 4 shuffled | +0.3856 [+0.3695, +0.4031] |

### What if we replace the original matrices?

Here the pretrained attention and feed-forward matrices themselves are truncated. The embedding table and normalizations remain intact. The totals include them. This control received no retraining.

| Model | Total MB | Perplexity ↓ | Top-1 accuracy |
|---|---:|---:|---:|
| Original | 723.64 | 19.18 | 43.641% |
| Rank 16 | 111.86 | 84,909,044 | 0.000% |
| Rank 64 | 163.96 | 69,535,444 | 0.258% |
| Rank 128 | 233.43 | 2,833,263 | 0.077% |

Intervals resample adjacent groups of 16 test windows together, 10,000 times, after averaging over available training runs. They capture sensitivity to the test text. They do not cover model selection, new training orders or domains. MB denotes one million bytes of weights, excluding headers, code, tokenizer, optimizer state and runtime buffers.
