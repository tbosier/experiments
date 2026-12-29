# Walking times and held-out outcomes

Each row averages six seeds. Pass means at least 231 of 256 validation trials. Hours of robot time run in parallel. One update comprises 65,536 decisions. The first passing checkpoint is tested on 512 separate starts per seed. A miss is charged the entire budget. All times are in seconds, after GPU setup. Full costs include the complete prior lesson.

## Original comparison · level walking

| Method | Passed | New updates | New actions | New s | Prior s | Total updates | Total s | Checks s¹ | Test | Fell | Healthy² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Flat, no foot bonus | 3/6 | 85.33 | 5,592,405 | 3.536 | 0.000 | 85.33 | 3.536 | 1.347 | 53.68% | 3.29% | 53.68% |
| Flat | 6/6 | 48.00 | 3,145,728 | 1.985 | 0.000 | 48.00 | 1.985 | 0.844 | 99.84% | 0.00% | 99.84% |
| Varied | 6/6 | 32.00 | 2,097,152 | 1.338 | 0.000 | 32.00 | 1.338 | 0.628 | 98.01% | 0.20% | 98.01% |

## Original comparison · left knee disabled

| Method | Passed | New updates | New actions | New s | Prior s | Total updates | Total s | Checks s¹ | Test | Fell | Healthy² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch | 6/6 | 114.67 | 7,514,795 | 4.757 | 0.000 | 114.67 | 4.757 | 1.750 | 98.67% | 0.33% | 95.51% |
| Flat first | 6/6 | 42.67 | 2,796,203 | 1.770 | 3.961 | 138.67 | 5.731 | 2.273 | 98.24% | 0.16% | 90.33% |
| Varied first | 6/6 | 32.00 | 2,097,152 | 1.327 | 4.005 | 128.00 | 5.331 | 2.130 | 98.44% | 0.03% | 96.45% |

**Flat first** used 72.00 fewer knee updates. Scratch divided by transfer was 2.69× for knee training and 0.83× including earlier training. Paired change in total training seconds was +0.97 [+0.31, +1.64].

**Varied first** used 82.67 fewer knee updates. Scratch divided by transfer was 3.59× for knee training and 0.89× including earlier training. Paired change in total training seconds was +0.57 [-0.31, +1.24].

Setup took 3.47 s. Running all arms through their caps took 322.11 s including setup, validation, held-out tests and saving files.

## Short lesson on new seeds · level walking

| Method | Passed | New updates | New actions | New s | Prior s | Total updates | Total s | Checks s¹ | Test | Fell | Healthy² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Varied | 6/6 | 32.00 | 2,097,152 | 1.349 | 0.000 | 32.00 | 1.349 | 0.637 | 96.81% | 0.20% | 96.81% |

## Short lesson on new seeds · left knee disabled

| Method | Passed | New updates | New actions | New s | Prior s | Total updates | Total s | Checks s¹ | Test | Fell | Healthy² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch | 6/6 | 117.33 | 7,689,557 | 4.871 | 0.000 | 117.33 | 4.871 | 1.787 | 97.92% | 0.07% | 99.87% |
| Varied first | 6/6 | 37.33 | 2,446,677 | 1.548 | 1.349 | 69.33 | 2.897 | 1.359 | 98.73% | 0.91% | 92.55% |

**Varied first** used 80.00 fewer knee updates. Scratch divided by transfer was 3.15× for knee training and 1.68× including earlier training. Paired change in total training seconds was -1.97 [-2.87, -1.18].

Setup took 3.44 s. Running all arms through their caps took 152.23 s including setup, validation, held-out tests and saving files.

¹ Checks include all validation through selection plus the entire prior validation schedule, separate from training. ² Healthy is level success with every motor working at the selected checkpoint. Brackets use the 2.5th and 97.5th percentiles over all 46,656 ordered resamples of the six seed pairs. These describe variation among those seeds on one GPU.

## After all scheduled updates

Test at update 96 for the original walking lessons, 32 for the short lesson and 160 for knee training. Reflection is supplied with the correct side. All other tests use unchanged weights.

| Study | Policy | Healthy | Slick | Uphill | Load | Left off | Right off | Right off, reflected |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| walk | Flat, no foot bonus | 39.00% | 66.89% | 0.75% | 44.95% | 0.07% | 0.00% | — |
| walk | Flat | 100.00% | 88.61% | 100.00% | 100.00% | 0.10% | 0.49% | — |
| walk | Varied | 100.00% | 99.15% | 99.87% | 99.93% | 0.49% | 0.33% | — |
| walk | Scratch | 91.93% | 70.41% | 85.06% | 74.19% | 100.00% | 0.00% | 99.93% |
| walk | Flat first | 99.61% | 66.31% | 92.84% | 99.25% | 100.00% | 1.33% | 99.97% |
| walk | Varied first | 99.93% | 81.28% | 91.44% | 100.00% | 99.97% | 0.39% | 99.97% |
| short | Varied | 96.81% | 86.56% | 26.20% | 76.86% | 0.00% | 0.00% | — |
| short | Scratch | 97.04% | 63.25% | 84.51% | 94.99% | 98.31% | 0.00% | 98.63% |
| short | Varied first | 92.77% | 55.37% | 82.52% | 90.07% | 99.93% | 0.00% | 100.00% |

Reloaded 30 knee checkpoints and replayed the same 15,360 starts. 15 outcomes changed, at most 2 per checkpoint. The main comparison retains the original test. The healthy test at the selected checkpoint comes from the reload. See [paired measurements](trials.csv).

## Choosing a side without retraining

Each condition has 3,072 starts across six varied-practice actors after 160 knee updates. The check time is supplied. The fresh two-pulse batch includes a matched one-pulse rule. Known means the correct side was supplied. The last column is how often the rule chose the right-side reflection on actual right failures.

| Experiment | Method | Healthy | Left off | Right off | Fell with right off | Reflected with right off |
|---|---|---:|---:|---:|---:|---:|
| Start | Unchanged | 100.00% | 99.97% | 0.78% | 86.04% | 0.00% |
| Start | Pulse only | 100.00% | 100.00% | 0.49% | 86.23% | 0.00% |
| Start | Inferred side | 100.00% | 100.00% | 99.84% | 0.16% | 99.84% |
| Start | Pulse + known | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% |
| Start | Known, no pulse | 100.00% | 99.97% | 100.00% | 0.00% | 100.00% |
| Moving | Unchanged | 100.00% | 98.63% | 1.46% | 90.30% | 0.00% |
| Moving | Pulse only | 100.00% | 97.56% | 1.92% | 88.51% | 0.00% |
| Moving | Inferred side | 100.00% | 79.07% | 48.18% | 44.11% | 52.83% |
| Moving | Pulse + known | 100.00% | 97.59% | 92.09% | 4.62% | 100.00% |
| Moving | Known, no pulse | 100.00% | 98.63% | 89.91% | 6.38% | 100.00% |
| Moving, two pulses | Unchanged | 99.97% | 98.57% | 1.69% | 90.92% | 0.00% |
| Moving, two pulses | Pulse only | 99.97% | 97.79% | 2.25% | 89.88% | 0.00% |
| Moving, two pulses | Inferred side | 99.97% | 96.55% | 91.02% | 7.06% | 100.00% |
| Moving, two pulses | Pulse + known | 99.97% | 97.79% | 90.98% | 7.06% | 100.00% |
| Moving, two pulses | Known, no pulse | 99.97% | 98.60% | 89.32% | 7.62% | 100.00% |
| Moving, two pulses | One-pulse rule | 99.97% | 79.56% | 48.24% | 45.15% | 52.54% |
