# Dispenser results

Each row averages 12 pairs. The first name is the lesson and the second is how the agent practiced on arrival. A pass requires 95% successful fills and at most 35% probes on validation. All methods get 1,024 simulated action outcomes per update. Counts include the lesson only in the total columns.

| Method | Passes | New updates | New ms | Total updates | Total outcomes | Total ms | Validation ms | Test % | Test probes % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none+ppo | 12 | 23.33 | 12.463 | 23.33 | 23,893 | 12.463 | 1.834 | 97.67 | 31.53 |
| none+branch | 12 | 29.00 | 15.330 | 29.00 | 29,696 | 15.330 | 2.216 | 98.05 | 32.68 |
| none+independent | 12 | 28.67 | 15.137 | 28.67 | 29,355 | 15.137 | 2.174 | 97.97 | 31.56 |
| ppo+ppo | 12 | 0.67 | 0.356 | 32.67 | 33,451 | 17.371 | 0.314 | 97.48 | 21.68 |
| ppo+branch | 12 | 1.00 | 0.529 | 33.00 | 33,792 | 17.544 | 0.346 | 97.59 | 21.68 |
| branch+ppo | 12 | 1.33 | 0.711 | 33.33 | 34,133 | 17.709 | 0.372 | 97.36 | 23.03 |
| branch+branch | 12 | 1.00 | 0.530 | 33.00 | 33,792 | 17.528 | 0.347 | 97.28 | 23.11 |
| independent+independent | 12 | 1.33 | 0.704 | 33.33 | 34,133 | 17.623 | 0.359 | 97.25 | 22.59 |

## First attempts and robustness

Percent successful. Arrival and end refer to the changed distribution before and after 128 updates. Lesson, new and reversed refer to the selected checkpoint. The first column is the no-update result even for a fresh agent.

| Method | Arrival | End | Old lesson | New gaps | Reversed sign |
|---|---:|---:|---:|---:|---:|
| none+ppo | 75.94 | 99.50 | 98.16 | 97.88 | 65.49 |
| none+branch | 75.94 | 99.53 | 98.40 | 98.37 | 66.37 |
| none+independent | 75.94 | 99.50 | 98.50 | 98.37 | 65.46 |
| ppo+ppo | 97.17 | 99.51 | 97.61 | 98.21 | 63.15 |
| ppo+branch | 97.17 | 99.54 | 97.61 | 98.32 | 63.23 |
| branch+ppo | 97.01 | 99.48 | 97.59 | 97.75 | 60.35 |
| branch+branch | 97.01 | 99.53 | 97.48 | 97.72 | 60.17 |
| independent+independent | 96.94 | 99.54 | 97.59 | 97.80 | 59.90 |

## Which policy should actually be used?

On arrival, utility equals the chance of success minus 0.14 times the rate of extra releases. The overshoot column counts errors above 5 mL. Maximum possible error is far below the 50 mL headroom. This setup cannot assess actual spills.

| Policy | Success % | Extra release % | Success without test % | Overshoot % | Utility |
|---|---:|---:|---:|---:|---:|
| fixed | 51.19 | 0.00 | 51.19 | 24.22 | 0.5119 |
| never | 89.89 | 0.00 | 89.89 | 8.25 | 0.8989 |
| always | 100.00 | 100.00 | 0.00 | 0.00 | 0.8600 |
| information | 99.54 | 51.86 | 47.69 | 0.20 | 0.9228 |
| rule | 99.54 | 25.37 | 74.17 | 0.20 | 0.9599 |
| none+ppo | 97.67 | 31.53 | 66.15 | 0.72 | 0.9326 |
| none+branch | 98.05 | 32.68 | 65.36 | 0.72 | 0.9347 |
| none+independent | 97.97 | 31.56 | 66.41 | 0.76 | 0.9355 |
| ppo+ppo | 97.48 | 21.68 | 75.80 | 1.24 | 0.9444 |
| ppo+branch | 97.59 | 21.68 | 75.91 | 1.17 | 0.9456 |
| branch+ppo | 97.36 | 23.03 | 74.33 | 1.24 | 0.9414 |
| branch+branch | 97.28 | 23.11 | 74.17 | 1.20 | 0.9405 |
| independent+independent | 97.25 | 22.59 | 74.66 | 1.22 | 0.9409 |

## Paired differences from fresh PPO

Intervals are two-sided 95% Student t intervals for differences over 12 independent seed pairs. Times exclude validation. Negative time favors the listed method.

| Method | New ms | Total ms | Success points | Probe points |
|---|---:|---:|---:|---:|
| none+branch | +2.87 [+0.78, +4.95] | +2.87 [+0.78, +4.95] | +0.37 [-0.45, +1.19] | +1.16 [-0.95, +3.26] |
| none+independent | +2.67 [-0.71, +6.06] | +2.67 [-0.71, +6.06] | +0.29 [-0.53, +1.11] | +0.03 [-1.84, +1.91] |
| ppo+ppo | -12.11 [-15.74, -8.48] | +4.91 [+1.24, +8.57] | -0.20 [-1.08, +0.69] | -9.85 [-14.76, -4.93] |
| ppo+branch | -11.93 [-15.70, -8.16] | +5.08 [+1.27, +8.89] | -0.08 [-1.05, +0.89] | -9.85 [-14.76, -4.93] |
| branch+ppo | -11.75 [-15.30, -8.21] | +5.25 [+1.69, +8.80] | -0.31 [-1.31, +0.69] | -8.50 [-12.74, -4.26] |
| branch+branch | -11.93 [-15.33, -8.53] | +5.06 [+1.65, +8.48] | -0.39 [-1.29, +0.51] | -8.41 [-12.76, -4.07] |
| independent+independent | -11.76 [-15.35, -8.17] | +5.16 [+1.57, +8.75] | -0.42 [-1.31, +0.46] | -8.94 [-13.52, -4.35] |
