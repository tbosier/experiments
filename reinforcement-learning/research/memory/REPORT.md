# Linked recall and offline learning

## Finding a related calibration

Accuracy before taking any diagnostic action. Eight paired seeds and 2,048 questions per test per seed. Timings cover 128 supervised updates of 256 examples each. Inference is the mean time to answer a batch of 2,048 with eight devices. Fixed readers use no learned weights.

| Reader | Basic % | 32 devices % | Rescaled % | Noisy % | Replaced % | 90% passes | Train ms | Infer ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| unlinked | 55.49 | 51.81 | 56.35 | 56.34 | 49.94 | — | 0.00 | 0.103 |
| dot_chain | 99.57 | 98.20 | 72.62 | 94.65 | 49.96 | — | 0.00 | 0.087 |
| cosine_chain | 100.00 | 100.00 | 100.00 | 98.05 | 50.00 | — | 0.00 | 0.211 |
| flat_dot | 74.72 | 66.47 | 63.68 | 70.75 | 50.06 | 2 | 256.72 | 0.325 |
| flat_cosine | 74.73 | 67.65 | 73.69 | 71.37 | 50.40 | 2 | 379.68 | 0.452 |
| typed_dot | 86.91 | 80.11 | 67.11 | 80.13 | 50.23 | 5 | 256.35 | 0.271 |
| typed_cosine | 95.80 | 94.35 | 95.06 | 86.90 | 50.01 | 7 | 328.69 | 0.396 |

## From experience to weights

12 independent batches of 1,024 histories. Rate of predicting remaining volume within 5 mL. Each visit adds one calibration. Related devices share the underlying calibration and have no local exception. Return visits include exceptional devices. Old and unrelated tests use different calibrations.

| Method | Related 1 | Related 4 | Related 12 | Return 12 | Notes erased | Old | Unrelated | Notes kept | 12 fits ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fresh | 52.49 | 67.53 | 86.04 | 81.96 | 81.96 | 56.55 | 44.22 | 0.00 | 3.133 |
| static | 60.11 | 60.21 | 60.01 | 52.10 | 52.10 | 100.00 | 59.74 | 0.00 | 0.249 |
| notes | 60.11 | 60.21 | 60.01 | 100.00 | 52.10 | 100.00 | 59.74 | 12.00 | 0.313 |
| update | 66.81 | 71.94 | 74.76 | 71.82 | 71.82 | 52.67 | 41.97 | 0.00 | 1.277 |
| sleep | 66.81 | 73.73 | 86.45 | 82.08 | 82.08 | 56.79 | 44.32 | 0.00 | 2.964 |
| sleep_notes | 66.81 | 73.73 | 86.45 | 100.00 | 82.08 | 56.79 | 44.32 | 12.00 | 2.971 |
| reject_outliers | 67.19 | 80.95 | 96.88 | 84.77 | 84.77 | 62.41 | 46.87 | 0.00 | 12.434 |
| selective | 67.19 | 80.95 | 96.88 | 100.00 | 84.77 | 62.41 | 46.87 | 1.86 | 12.845 |

The 128-example source fit averaged 0.228 ms per batch. Fitting times include GPU computation for the entire batch of 1,024 histories. Measurement, testing and file output are separate.

## Restart with two calibrations

A separate process loaded the source and robustly fitted weights. Both equipment families are equally common. Each has 64 fresh queries per history. The supplied noisy family label is right 90% of the time. An early test reveals the true remaining volume to within 0.5 mL.

| Choice | Source % | Related % | Mean % | Extra tests % |
|---|---:|---:|---:|---:|
| latest | 62.47 | 96.87 | 79.67 | 0.00 |
| base | 100.00 | 60.17 | 80.09 | 0.00 |
| perfect_label | 100.00 | 96.87 | 98.43 | 0.00 |
| noisy_label | 96.22 | 93.21 | 94.71 | 0.00 |
| selective_test | 99.97 | 97.94 | 98.96 | 37.54 |
| always_test | 100.00 | 100.00 | 100.00 | 100.00 |
