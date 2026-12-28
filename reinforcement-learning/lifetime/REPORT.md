# Learning across ten problems

[Design](DESIGN.md) · [First experiment](scores.csv) · [New seeds with restarts](restart/scores.csv)

![Actions needed at each task position](comparison.png)

Every position averages the same ten tasks. One PPO update uses 512 simulator actions. An agent stops as soon as its expected return covers 90% of the gap between uniform random play and optimal play. Runs that miss count at the 24,576-action cap plus any selection trials. Positive savings favor task ten. The intervals resample 12 independent seed blocks in pairs 20,000 times, with all ten rotations kept together.

## First experiment

| Method | Actions at 2 | Actions at 10 | Saved at 10 vs 2, 95% interval | Saved at 10 vs scratch, 95% interval | ms at 2 | ms at 10 |
|---|---:|---:|---:|---:|---:|---:|
| Separate from scratch | 5,188 | 5,188 | +0 [+0, +0] | +0 [+0, +0] | 58.7 | 62.5 |
| Keep fine-tuning | 9,737 | 18,624 | -8,887 [-11,000, -6,558] | -13,436 [-15,479, -11,149] | 116.3 | 220.9 |
| Family library | 5,286 | 6,357 | -1,071 [-1,792, -307] | -1,169 [-2,061, -290] | 63.2 | 74.0 |
| Rank-4 library | 5,282 | 6,426 | -1,143 [-1,903, -341] | -1,237 [-2,155, -324] | 61.8 | 78.7 |
| One replayed actor | 9,737 | 7,369 | +2,368 [+1,003, +3,738] | -2,180 [-2,859, -1,404] | 157.3 | 156.8 |
| Try every policy | 7,181 | 9,617 | -2,436 [-4,100, -1,139] | -4,429 [-5,875, -3,281] | 84.0 | 108.8 |

| Method | All ten actions | PPO updates | Sleep updates | Seconds | Qualified when trained | Still qualified at end | Mean final score | Bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Separate from scratch | 51,883 | 101.33 | 0 | 0.613 | 92.50% | 92.50% | 94.27% | 94,760 |
| Keep fine-tuning | 147,674 | 288.43 | 0 | 1.743 | 59.83% | 7.50% | -4.62% | 9,476 |
| Family library | 58,027 | 113.33 | 0 | 0.688 | 86.17% | 86.17% | 90.26% | 94,760 |
| Rank-4 library | 58,334 | 113.93 | 0 | 0.701 | 86.17% | 81.92% | 89.74% | 34,956 |
| One replayed actor | 83,665 | 163.41 | 576 | 1.483 | 84.17% | 47.25% | 76.45% | 9,476 |
| Try every policy | 80,367 | 150.22 | 0 | 0.924 | 80.08% | 80.08% | 91.06% | 94,760 |

Only the second member of each family appears below. These paired comparisons use identical task positions for each baseline. Parentheses show the fraction reaching the target before storage.

| Problem | Separate from scratch | Keep fine-tuning | Family library | Rank-4 library | One replayed actor | Try every policy |
|---|---:|---:|---:|---:|---:|---:|
| Inventory | 1,374 (100%) | 12,817 (74%) | 678 (100%) | 704 (100%) | 3,456 (96%) | 1,200 (99%) |
| Corridor | 2,948 (100%) | 19,332 (30%) | 3,401 (100%) | 3,435 (100%) | 11,042 (67%) | 4,508 (92%) |
| Dispatch | 5,052 (100%) | 17,651 (45%) | 1,387 (100%) | 1,425 (100%) | 7,181 (90%) | 8,822 (75%) |
| Stopping | 3,708 (100%) | 15,215 (64%) | 2,406 (100%) | 2,615 (100%) | 5,820 (92%) | 7,155 (89%) |
| Logic gates | 13,222 (63%) | 20,117 (35%) | 24,576 (0%) | 24,576 (0%) | 8,371 (85%) | 20,891 (25%) |

## Fresh seeds, with a limit on reuse

After seeing failures on the logic gates, we added one rule. If the retrieved partner misses the target after four PPO updates, discard it and start fresh within the same 48-update budget. The rule applies to all five families. This follow-up uses different seeds for the same task definitions. Compare methods within a table.

| Method | Actions at 2 | Actions at 10 | Saved at 10 vs 2, 95% interval | Saved at 10 vs scratch, 95% interval | ms at 2 | ms at 10 |
|---|---:|---:|---:|---:|---:|---:|
| Separate from scratch | 4,395 | 4,395 | +0 [+0, +0] | +0 [+0, +0] | 61.0 | 66.2 |
| Family library | 4,651 | 6,327 | -1,677 [-2,210, -1,118] | -1,933 [-2,351, -1,468] | 66.6 | 86.1 |
| Rank-4 library | 4,681 | 6,515 | -1,835 [-2,406, -1,250] | -2,121 [-2,569, -1,647] | 67.1 | 94.4 |
| Library + restart | 4,442 | 3,648 | +794 [+77, +1,434] | +747 [-30, +1,455] | 66.8 | 52.4 |
| Rank 4 + restart | 4,501 | 3,891 | +610 [-324, +1,374] | +503 [-448, +1,306] | 65.4 | 59.3 |

| Method | All ten actions | PPO updates | Sleep updates | Seconds | Qualified when trained | Still qualified at end | Mean final score | Bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Separate from scratch | 43,947 | 85.83 | 0 | 0.625 | 97.50% | 97.50% | 95.24% | 94,760 |
| Family library | 53,751 | 104.98 | 0 | 0.768 | 88.75% | 88.75% | 90.64% | 94,760 |
| Rank-4 library | 55,040 | 107.50 | 0 | 0.792 | 88.75% | 86.08% | 90.80% | 34,956 |
| Library + restart | 40,870 | 79.83 | 0 | 0.598 | 98.33% | 98.33% | 95.46% | 94,760 |
| Rank 4 + restart | 42,381 | 82.78 | 0 | 0.619 | 98.33% | 94.83% | 95.06% | 34,956 |

Only the second member of each family appears below. These paired comparisons use identical task positions for each baseline. Parentheses show the fraction reaching the target before storage.

| Problem | Separate from scratch | Family library | Rank-4 library | Library + restart | Rank 4 + restart |
|---|---:|---:|---:|---:|---:|
| Inventory | 1,536 (100%) | 772 (100%) | 751 (100%) | 875 (100%) | 853 (100%) |
| Corridor | 2,270 (100%) | 2,615 (100%) | 2,620 (100%) | 3,584 (100%) | 3,678 (100%) |
| Dispatch | 5,397 (100%) | 1,737 (100%) | 2,590 (100%) | 2,748 (100%) | 3,930 (100%) |
| Stopping | 4,250 (100%) | 2,116 (100%) | 2,569 (100%) | 3,162 (100%) | 3,418 (100%) |
| Logic gates | 8,559 (88%) | 24,576 (0%) | 24,576 (0%) | 8,567 (96%) | 8,567 (96%) |

## Reading the numbers

The clock includes lookup, PPO, stopping checks, storage and any sleep. It excludes construction of the task tables, shared random streams and the separate retention audit. CPU workers ran concurrently. The primary cost is sampled interactions, with offline updates reported separately. The reported bytes are resident float32 policy weights and patches for all ten tasks, including a shared base when needed.

Qualification is measured immediately after training. Retention measures all ten policies at the end, with compression or sleep applied. The mean score uses the same random-to-optimal normalization, and can fall below zero. Known family membership is supplied. A later task is more likely to have a matching predecessor. This design does not test discovery of families or transfer to an eleventh unseen family.
