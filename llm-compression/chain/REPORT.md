# Learning a text stream in eight pieces

[Protocol](README.md) · [Summaries](scores.csv) · [Each checkpoint](history.csv) · [Omissions](removed.csv)

![Prediction as more chunks arrive and the effects of omitting each patch](comparison.png)

All runs learned from the same 2,467,890 next-token targets in the same order and used 605 optimizer steps. The test covers 300,645 predictions. The original 269.03 MB model is shared. Extra bytes count FP16 weight changes without file headers. Lower perplexity is better.

| Treatment | Extra MB | Test perplexity | Accuracy | Loss improvement kept | Train s | Compress s | Total s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pretrained | 0.000 | 26.149 | 40.06% | 0.0% | 0.00 | 0.00 | 0.00 |
| Continuous | 212.337 | 17.277 | 44.79% | 100.0% | 46.17 | 0.00 | 46.17 |
| Reset optimizer only | 212.337 | 17.283 | 44.80% | 99.9% | 49.12 | 0.00 | 49.12 |
| Continuous → rank 32 | 19.538 | 17.529 | 44.57% | 96.5% | 46.17 | 3.32 | 49.49 |
| Reset → rank 32 | 19.538 | 17.540 | 44.57% | 96.4% | 49.12 | 2.78 | 51.89 |
| Eight rank-4 changes | 19.538 | 18.024 | 44.18% | 89.8% | 50.89 | 24.19 | 75.08 |
| Continuous → rank 4 | 2.442 | 18.644 | 43.60% | 81.6% | 46.17 | 3.00 | 49.17 |
| Reset → rank 4 | 2.442 | 18.656 | 43.58% | 81.5% | 49.12 | 3.15 | 52.27 |
| Chain → rank 4 | 2.442 | 18.152 | 44.09% | 88.1% | 50.89 | 26.74 | 77.63 |
| One rolling rank 4 | 2.442 | 18.077 | 44.17% | 89.1% | 47.88 | 20.96 | 68.84 |
| Train rank 4 directly | 2.442 | 17.398 | 44.66% | 98.3% | 92.23 | 0.00 | 92.23 |

The improvement kept is the share of the continuous run’s decrease in mean log loss, measured relative to the starting model. The clock excludes scoring, loading the original model, copying reference weights and independent replay verification. Compression includes SVD, writing and applying the patch. The reset rank-four comparison takes the first four directions of its rank-32 export and counts that export in its time.

## Paired comparisons on the same test windows

A positive difference means the first option made worse predictions. Intervals resample 16-window test blocks 10,000 times. This experiment uses one stream in corpus order. The intervals omit variation in training order.

| First minus second | Extra nats per prediction, 95% interval |
|---|---:|
| Reset optimizer only vs Continuous | +0.0003 [-0.0003, +0.0009] |
| Eight rank-4 changes vs Continuous | +0.0423 [+0.0393, +0.0457] |
| Eight rank-4 changes vs Continuous → rank 32 | +0.0278 [+0.0263, +0.0295] |
| Eight rank-4 changes vs Reset → rank 32 | +0.0272 [+0.0256, +0.0290] |
| Chain → rank 4 vs Continuous → rank 4 | -0.0267 [-0.0289, -0.0246] |
| Chain → rank 4 vs Reset → rank 4 | -0.0274 [-0.0297, -0.0252] |
| One rolling rank 4 vs Chain → rank 4 | -0.0041 [-0.0045, -0.0037] |
| Train rank 4 directly vs One rolling rank 4 | -0.0383 [-0.0403, -0.0362] |

## Earlier text

The last 32 windows in every chunk were reserved before learning. The table reports perplexity on each group at three times. Later chunks can help an earlier one when their text has shared structure.

| Chunk | Original | Chain just after this chunk | Chain at the end | Continuous at the end | Rolling at the end |
|---:|---:|---:|---:|---:|---:|
| 1 | 24.973 | 19.955 | 17.320 | 16.496 | 17.353 |
| 2 | 21.966 | 16.553 | 15.571 | 14.879 | 15.603 |
| 3 | 27.920 | 20.006 | 19.416 | 18.582 | 19.487 |
| 4 | 29.338 | 20.358 | 19.931 | 18.992 | 20.012 |
| 5 | 28.044 | 19.328 | 19.175 | 18.454 | 19.230 |
| 6 | 29.386 | 19.894 | 19.799 | 18.747 | 19.869 |
| 7 | 33.739 | 23.028 | 23.012 | 21.783 | 23.137 |
| 8 | 24.584 | 17.336 | 17.336 | 16.780 | 17.358 |

## Are the increments specific to individual chunks?

We removed each update in turn and kept the other seven, without refitting. Loss increases below are thousandths of a nat per prediction on the reserved windows. Later weights were learned with the removed update present. This tests reliance on the saved changes, and cannot simulate training without a chunk.

| Update removed | Its own text | Other seven groups |
|---:|---:|---:|
| 1 | +177.933 | +181.362 |
| 2 | +54.053 | +53.967 |
| 3 | +27.656 | +23.951 |
| 4 | +14.525 | +13.849 |
| 5 | +7.877 | +10.073 |
| 6 | +6.387 | +4.988 |
| 7 | +2.162 | +2.533 |
| 8 | +1.390 | +1.296 |
| Mean | +36.498 | +36.502 |

Omitting an update hurt its own group more than the average of the other groups in 5 of eight cases. Consecutive chunks are arbitrary text segments. This is a descriptive diagnostic of shared predictions, with no semantic task boundaries supplied.
