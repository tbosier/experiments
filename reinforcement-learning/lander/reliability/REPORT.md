# Can a pilot use the motion it didn’t command?

The last study froze a correction selected on one pilot, then ran all six saved pilots on 256 new starts per condition. Coast spends the first step without firing the engines. Correction uses the same opening. It adds a prediction of drift and spin to the inputs of the frozen policy.

| World | Untouched | Coast | Corrected | Change vs coast, points [95%] | Pilots improved | Impacts¹ | Exits¹ | Timeouts¹ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| home | 94.01% | 93.95% | 93.75% | -0.2 [-1.4, +1.0] | 2/6 | 44 | 1 | 51 |
| gravity | 89.65% | 89.26% | 89.06% | -0.2 [-1.7, +1.3] | 1/6 | 116 | 24 | 28 |
| wind | 53.32% | 52.60% | 64.84% | +12.2 [+8.7, +15.8] | 6/6 | 426 | 65 | 49 |
| both | 30.14% | 29.56% | 37.24% | +7.7 [+4.8, +10.6] | 6/6 | 840 | 112 | 12 |
| weak | 81.58% | 83.33% | 82.68% | -0.7 [-2.2, +1.0] | 3/6 | 202 | 28 | 36 |

¹ Failure counts are for the corrected controller over 1,536 flights per row. Intervals resample the 256 shared starts 4,000 times, keeping the six pilots together. They condition on the saved policies. The same six pilots participated in initial screening. [Every method and failure count](scores.csv).

## First screen · 128 fresh starts per world

| Controller | Normal | Gravity | Wind | Both | Weak thrust |
|---|---:|---:|---:|---:|---:|
| Scratch, selected or capped | — | — | — | — | 63.3% |
| Sequence, individual average | 95.1% | 91.4% | 56.6% | 30.5% | 82.3% |
| pilot-46 | 97.7% | 96.9% | 68.8% | 43.0% | 89.1% |
| mean | 96.9% | 96.1% | 53.9% | 26.6% | 84.4% |
| mirror-41 | 5.5% | 5.5% | 29.7% | 12.5% | 7.0% |
| mirror-mean | 99.2% | 93.8% | 53.1% | 20.3% | 86.7% |
| coast-mean | 97.7% | 93.8% | 38.3% | 15.6% | 83.6% |
| coast-mirror-mean | 99.2% | 92.2% | 39.1% | 12.5% | 82.0% |
| feedback-3 | 82.0% | 46.9% | 25.8% | 7.0% | 42.2% |

Sequence minus scratch on weak thrust was +19.0 [+14.2, +23.4] percentage points. First-screen coast methods stop firing when a leg touches. The later coast experiments use a single idle step at the beginning.

## Slower descent · 256 new starts per world

| Controller | Normal | Gravity | Wind | Both | Weak thrust |
|---|---:|---:|---:|---:|---:|
| original | 98.4% | 95.3% | 66.0% | 37.5% | 96.1% |
| slow | 100.0% | 96.1% | 48.4% | 13.7% | 99.2% |
| adjusted | 94.9% | 94.5% | 67.6% | 34.4% | 95.7% |

## Controller selection · 512 new starts per world

| Controller | Normal | Gravity | Wind | Both | Weak thrust |
|---|---:|---:|---:|---:|---:|
| baseline | 96.7% | 95.3% | 64.5% | 38.9% | 92.2% |
| coast | 97.3% | 93.4% | 65.2% | 40.0% | 93.8% |
| route | 97.7% | 93.9% | 64.8% | 40.0% | 94.1% |
| correct | 96.1% | 94.3% | 75.8% | 48.8% | 92.2% |
| both | 96.5% | 95.1% | 75.4% | 48.8% | 92.4% |

Route uses the slower hand-built controller when the first coast suggests calm air. Correct keeps the neural policy and adjusts for unexpected drift and spin. Both combines these changes. The first coast rule often missed calm air.

## Time spent running these comparisons

| Study | Development flights | Dev actions | Dev s | Test flights | Test actions | Test s | Total s |
|---|---:|---:|---:|---:|---:|---:|---:|
| flights | 1,440 | 339,663 | 5.37 | 8,448 | 2,840,676 | 43.09 | 48.47 |
| approach | 3,360 | 1,149,233 | 16.70 | 3,840 | 1,387,631 | 19.88 | 36.59 |
| router | 1,728 | 485,529 | 8.79 | 12,800 | 3,786,823 | 60.89 | 69.69 |
| replicate | 0 | 0 | 0.00 | 23,040 | 6,651,111 | 104.68 | 104.69 |

The four completed Mac runs took 259.44 s for 54,656 flights including development. These timings cover the serial game, inference and selection work. They exclude setup, failed launches, trace inspection and the [original GPU training](../adaptation/REPORT.md). All new methods used zero additional gradient updates.
