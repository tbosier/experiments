# Inventory transfer results

![Training time and individual service coverage](comparison.svg)

## How soon can an agent run 30 warehouses?

One independent policy at a time on an RTX 5090. These are means across 16 matched seeds. Times include the validation checks until the first pass. Training continued afterward so we could compare the same budgets. All methods have the same stock formulas and observations. Scratch has no trained weights.

| Start | Passed | New seconds | New speed vs scratch | New updates | Fewer | New network-days |
|---|---:|---:|---:|---:|---:|---:|
| Scratch | 16/16 | 0.15231 | 1.00× | 56.25 | 0.00 | 151,200 |
| One warehouse | 16/16 | 0.07764 | 1.96× | 28.25 | 28.00 | 75,936 |
| Two, four or six | 16/16 | 0.06422 | 2.37× | 23.25 | 33.00 | 62,496 |

| Start | Prior seconds | Prior updates | Total seconds | Total speed vs scratch | Total updates | Updates saved | Total network-days |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scratch | 0.00000 | 0 | 0.15231 | 1.00× | 56.25 | 0.00 | 151,200 |
| One warehouse | 0.06062 | 32 | 0.13825 | 1.10× | 60.25 | -4.00 | 161,952 |
| Two, four or six | 0.07209 | 32 | 0.13631 | 1.12× | 55.25 | 1.00 | 148,512 |

| Start | Updates to service alone | New training only (s) | Including lesson, no checks (s) | Through update 128 with checks (s), excluding lesson |
|---|---:|---:|---:|---:|
| Scratch | 8.00 | 0.12188 | 0.12188 | 0.34370 |
| One warehouse | 0.00 | 0.06132 | 0.12194 | 0.34403 |
| Two, four or six | 0.00 | 0.05042 | 0.12251 | 0.34341 |

### Paired differences from scratch

The prespecified comparison uses the mixed lesson. Negative differences mean less work. Intervals use 20,000 paired bootstrap samples of the training seeds. The same panels serve every method, so these intervals do not measure variation across a new business generator or hardware.

| Mixed minus scratch | Mean | 95% interval | Pairs using less |
|---|---:|---:|---:|
| New updates | -33.00 | [-39.25, -26.50] | 16/16 |
| New time (s) | -0.08808 | [-0.10487, -0.07085] | 16/16 |
| Total updates | -1.00 | [-7.25, 5.50] | 9/16 |
| Total time (s) | -0.01599 | [-0.03280, 0.00127] | 10/16 |
| Training without checks, including lesson (s) | 0.00063 | [-0.01301, 0.01464] | 9/16 |

Each update samples 64 businesses for 42 days. A network-day includes all locations and three products. One model uses 1,730 FP32 parameters (6,920 bytes). The 30-warehouse compilation and first training block took 1.10 s with the existing JAX cache. Setup, scenario generation for evaluation, test scoring, serialization and compilation are excluded from warm times. Training includes its own simulation draws. Calibrating 2,912 rule settings on the validation networks took 5.70 s once, shared across comparisons.

## Customer service and expense on 2,048 unseen networks

Pass at the first check with 99% of units filled and 98% of requested units on time on **each** validation panel, plus pooled expense at or below 4.29054 per unit delivered. The conventional base-stock rule set that validation ceiling. Test outcomes played no role in choosing checkpoints.

Short lines are nonempty daily customer-product requests missing any quantity. Businesses passing is the proportion of networks individually clearing both service floors, irrespective of cost. One business has one simulated trajectory. Fill and on-time rates pool units within each seed. Expense is in synthetic currency per delivered unit, including purchases, storage and both transport legs. The training penalties are excluded.

### First combined pass and conventional rules

| Start | Fill | On time | Short lines | Businesses passing | Buying | Storage | Freight | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base stock | 99.155% | 98.025% | 1.143% | 52.881% | 2.4309 | 1.2418 | 0.5920 | 4.2647 |
| Backup-aware rule | 99.093% | 97.990% | 1.208% | 48.145% | 2.4305 | 1.1927 | 0.5945 | 4.2177 |
| Scratch | 99.319% | 98.406% | 0.898% | 80.432% | 2.4328 | 1.2150 | 0.5931 | 4.2409 |
| One warehouse | 99.312% | 98.392% | 0.923% | 79.788% | 2.4307 | 1.2243 | 0.5929 | 4.2478 |
| Two, four or six | 99.289% | 98.361% | 0.943% | 77.545% | 2.4343 | 1.2142 | 0.5930 | 4.2416 |

The backup-aware benchmark is the lowest-cost qualifying setting on the validation grid with an extra adjustment for the service capability of alternative warehouses. A validation pass can miss the floors on a new sample.

### Before 30-warehouse practice

| Start | Fill | On time | Short lines | Businesses passing | Buying | Storage | Freight | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch | 94.962% | 91.633% | 6.772% | 0.000% | 3.0948 | 0.5306 | 0.6147 | 4.2400 |
| One warehouse | 99.683% | 99.119% | 0.440% | 99.069% | 2.4822 | 1.5379 | 0.5866 | 4.6067 |
| Two, four or six | 99.404% | 98.580% | 0.811% | 91.098% | 2.4454 | 1.3515 | 0.5897 | 4.3865 |

### 128 updates including the lesson

| Start | Fill | On time | Short lines | Businesses passing | Buying | Storage | Freight | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch | 99.453% | 98.547% | 0.724% | 89.304% | 2.4325 | 1.2213 | 0.5926 | 4.2463 |
| One warehouse | 99.520% | 98.680% | 0.636% | 93.814% | 2.4289 | 1.2573 | 0.5918 | 4.2779 |
| Two, four or six | 99.457% | 98.555% | 0.718% | 89.627% | 2.4318 | 1.2239 | 0.5925 | 4.2483 |

### 128 updates on the new task alone

| Start | Fill | On time | Short lines | Businesses passing | Buying | Storage | Freight | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch | 99.453% | 98.547% | 0.724% | 89.304% | 2.4325 | 1.2213 | 0.5926 | 4.2463 |
| One warehouse | 99.516% | 98.666% | 0.645% | 92.331% | 2.4311 | 1.2519 | 0.5921 | 4.2750 |
| Two, four or six | 99.508% | 98.647% | 0.654% | 92.743% | 2.4329 | 1.2408 | 0.5922 | 4.2658 |

### Lowest validation cost among service passes

| Start | Fill | On time | Short lines | Businesses passing | Buying | Storage | Freight | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch | 99.314% | 98.285% | 0.904% | 74.777% | 2.4326 | 1.1738 | 0.5940 | 4.2003 |
| One warehouse | 99.275% | 98.210% | 0.961% | 68.991% | 2.4339 | 1.1568 | 0.5944 | 4.1851 |
| Two, four or six | 99.262% | 98.167% | 0.975% | 66.129% | 2.4363 | 1.1436 | 0.5948 | 4.1747 |

## Did the small-network skill survive?

Retest the same 512 independent earlier-size businesses before and after 128 updates on the large networks. No rehearsal or distillation is involved.

| Earlier lesson | Check | Fill | On time | Expense |
|---|---|---:|---:|---:|
| One warehouse | Before | 98.716% | 98.716% | 4.8419 |
| One warehouse | After | 98.532% | 98.532% | 4.6135 |
| Two, four or six | Before | 99.339% | 98.524% | 4.4815 |
| Two, four or six | After | 99.416% | 98.580% | 4.3403 |

## Exploratory comparison across businesses

Choose the qualifying checkpoint or rule covering the most individual validation businesses at a specified spending limit. Test those choices on **2,048 additional networks**. The larger budgets apply on validation only. These results use all 128 target updates for selection, so the first-pass training times above do not buy this extra search.

### 100% of the conventional validation cost

| Policy | Fill | On time | Short lines | Businesses passing | Buying | Storage | Freight | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base stock | 99.154% | 98.029% | 1.149% | 52.881% | 2.4400 | 1.2411 | 0.5877 | 4.2688 |
| Backup-aware rule | 99.233% | 98.244% | 1.026% | 72.705% | 2.4403 | 1.2347 | 0.5888 | 4.2638 |
| Scratch | 99.462% | 98.587% | 0.715% | 92.142% | 2.4412 | 1.2303 | 0.5880 | 4.2595 |
| One warehouse | 99.485% | 98.615% | 0.688% | 93.213% | 2.4375 | 1.2374 | 0.5880 | 4.2629 |
| Two, four or six | 99.485% | 98.613% | 0.687% | 93.167% | 2.4365 | 1.2367 | 0.5880 | 4.2612 |

### 102% of the conventional validation cost

| Policy | Fill | On time | Short lines | Businesses passing | Buying | Storage | Freight | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base stock | 99.325% | 98.362% | 0.921% | 79.980% | 2.4408 | 1.3054 | 0.5861 | 4.3323 |
| Backup-aware rule | 99.364% | 98.549% | 0.845% | 91.797% | 2.4396 | 1.3053 | 0.5882 | 4.3331 |
| Scratch | 99.603% | 98.882% | 0.529% | 98.273% | 2.4372 | 1.3118 | 0.5861 | 4.3352 |
| One warehouse | 99.613% | 98.901% | 0.519% | 98.416% | 2.4352 | 1.3164 | 0.5861 | 4.3377 |
| Two, four or six | 99.616% | 98.911% | 0.512% | 98.489% | 2.4379 | 1.3137 | 0.5861 | 4.3378 |

### 105% of the conventional validation cost

| Policy | Fill | On time | Short lines | Businesses passing | Buying | Storage | Freight | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base stock | 99.532% | 98.774% | 0.649% | 98.779% | 2.4394 | 1.4506 | 0.5842 | 4.4742 |
| Backup-aware rule | 99.644% | 99.039% | 0.483% | 99.951% | 2.4412 | 1.4488 | 0.5844 | 4.4743 |
| Scratch | 99.617% | 98.935% | 0.512% | 98.676% | 2.4390 | 1.3404 | 0.5856 | 4.3650 |
| One warehouse | 99.630% | 98.977% | 0.500% | 99.057% | 2.4386 | 1.3580 | 0.5852 | 4.3819 |
| Two, four or six | 99.643% | 98.981% | 0.479% | 99.133% | 2.4365 | 1.3543 | 0.5853 | 4.3761 |

[Plan](PLAN.md) · [Service follow-up](SERVICE.md) · [Run guide](REPRODUCE.md) · [Trials](trials.csv) · [Learning curves](curve.csv) · [Test outcomes](scores.csv) · [Service](service.csv) · [Retention](retention.csv) · [Paired comparisons](differences.csv)
