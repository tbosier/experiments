# Road learning rules on five held-out roads

[Design and interpretation](README.md) · [All arms and roads](summary.csv) · [Paired differences](paired.csv)

## Cost to reach 90% centered or exhaust the budget

Each row averages 48 matched seeds × 5 roads. One iteration buys 256 simulated transitions. Stop at the first validation pass, including iteration zero, or charge all 16 iterations on a miss. Miss counts are out of 240. Retest counts all selected policies below 90% on a separate stream, including capped runs.

These rows use only the action taken. Prior 1 means a 2,048-transition lesson. Now and late refer to immediate and delayed motion penalties. Times are mean Mac CPU wall times in microseconds. Total adds the lesson, target learning and validation through selection. Test scoring, output and one-time rule search are separate. Centered percentages use the test stream at zero target training, at selection and after all 16 iterations.

| Reward | Rule | Prior | Iterations | Miss | Retest | Lesson µs | Target µs | Checks µs | Total µs | Zero % | Selected % | Final % |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| now | Q | 0 | 11.25 | 111 | 135 | 0.0 | 51.0 | 317.9 | 369.0 | 43.43 | 87.68 | 85.93 |
| now | Q | 1 | 8.65 | 67 | 113 | 40.5 | 38.8 | 250.1 | 329.3 | 73.65 | 89.44 | 87.60 |
| now | tuned | 0 | 5.80 | 30 | 76 | 0.0 | 27.1 | 176.2 | 203.3 | 43.43 | 91.18 | 92.09 |
| now | tuned | 1 | 4.75 | 24 | 68 | 40.6 | 21.5 | 149.2 | 211.3 | 76.10 | 91.57 | 92.25 |
| now | found | 0 | 5.28 | 37 | 77 | 0.0 | 23.8 | 162.7 | 186.5 | 43.43 | 91.29 | 93.05 |
| now | found | 1 | 5.03 | 37 | 70 | 38.8 | 22.1 | 156.2 | 217.1 | 79.01 | 91.39 | 92.61 |
| late | Q | 0 | 12.38 | 133 | 158 | 0.0 | 56.5 | 347.7 | 404.1 | 43.43 | 84.96 | 84.06 |
| late | Q | 1 | 10.08 | 87 | 126 | 39.8 | 45.3 | 286.6 | 371.7 | 70.20 | 84.45 | 83.01 |
| late | tuned | 0 | 9.01 | 62 | 112 | 0.0 | 41.3 | 259.3 | 300.6 | 43.43 | 89.50 | 89.70 |
| late | tuned | 1 | 6.78 | 53 | 101 | 39.4 | 30.7 | 201.3 | 271.5 | 74.26 | 90.07 | 89.93 |
| late | found | 0 | 7.72 | 39 | 85 | 0.0 | 35.7 | 225.7 | 261.3 | 43.43 | 90.95 | 92.73 |
| late | found | 1 | 5.62 | 33 | 85 | 39.3 | 25.5 | 171.3 | 236.1 | 77.01 | 91.08 | 92.63 |

## Paired effects

Left minus right, from scratch with single-action updates unless labeled otherwise. Negative iterations save target training. Positive final points improve centering. Brackets give approximate 95% t intervals over 48 seed differences, averaging the same roads within each seed. They condition on these roads and chosen rules, with no correction for multiple comparisons.

| Reward | Roads | Comparison | Δ iterations | Δ final points |
|---|---|---|---:|---:|
| now | all | Tuned − Q | -5.45 [-6.03, -4.87] | +6.16 [+5.40, +6.91] |
| now | all | Found − Q | -5.97 [-6.62, -5.31] | +7.12 [+6.36, +7.88] |
| now | all | Found − tuned | -0.51 [-0.94, -0.09] | +0.96 [+0.68, +1.24] |
| now | all | Found with lesson − found | -0.25 [-0.63, +0.13] | -0.44 [-0.54, -0.34] |
| now | all | Found with alternatives − found | +0.12 [-0.30, +0.55] | +0.04 [-0.02, +0.10] |
| now | standard | Found with lesson − found | -3.16 [-3.75, -2.57] | +0.16 [+0.09, +0.23] |
| now | 9 | Found with lesson − found | +9.38 [+8.58, +10.17] | -2.66 [-3.13, -2.19] |
| now | 10 | Found with lesson − found | -1.15 [-1.27, -1.03] | -0.02 [-0.09, +0.05] |
| late | all | Tuned − Q | -3.37 [-3.78, -2.96] | +5.64 [+4.84, +6.45] |
| late | all | Found − Q | -4.66 [-5.06, -4.27] | +8.67 [+7.85, +9.49] |
| late | all | Found − tuned | -1.29 [-1.63, -0.95] | +3.03 [+2.37, +3.69] |
| late | all | Found with lesson − found | -2.09 [-2.68, -1.51] | -0.10 [-0.26, +0.07] |
| late | all | Found with alternatives − found | +0.20 [-0.11, +0.51] | +0.18 [+0.05, +0.31] |
| late | standard | Found with lesson − found | -3.96 [-4.80, -3.12] | +0.47 [+0.33, +0.61] |
| late | 9 | Found with lesson − found | +3.67 [+2.47, +4.87] | -1.89 [-2.47, -1.30] |
| late | 10 | Found with lesson − found | -2.25 [-2.49, -2.01] | 0.00 [-0.11, +0.10] |

Standard covers roads 6–8, road 9 reverses steering and road 10 doubles it. The paired CSV appends the prior and branch flags in that order to the method. For example, `found10` uses the lesson and observes one action per step.

## Counterfactual actions from scratch

Here the simulator supplies up to three action outcomes under the same disturbance, charging each to the transition budget. The comparison holds transitions fixed per iteration. It changes the number of states visited and the amount of work shared between actions.

| Reward | Rule | Iterations | Miss | Retest | Target µs | Total µs | Final % |
|---|---|---:|---:|---:|---:|---:|---:|
| now | Q | 5.60 | 44 | 101 | 10.7 | 181.9 | 90.30 |
| now | tuned | 5.42 | 36 | 79 | 10.2 | 176.5 | 92.91 |
| now | found | 5.41 | 37 | 80 | 10.0 | 176.3 | 93.08 |
| late | Q | 9.59 | 56 | 110 | 17.8 | 292.4 | 89.61 |
| late | tuned | 8.25 | 46 | 88 | 15.3 | 255.3 | 91.66 |
| late | found | 7.92 | 44 | 95 | 15.1 | 246.4 | 92.91 |
