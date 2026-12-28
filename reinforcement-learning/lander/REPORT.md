# Did the lessons pay for themselves?

![Full-task versus total training curves](comparison.png)

The table counts the second of two consecutive evaluations with a mean score of at least 200. Each check uses the same 16 evaluation starts and greedy actions. The final evaluation uses 100 separate starts per agent after the full equal budget. A run missing the threshold counts at the cap.

| Metric | Scratch PPO | Two specialists + PPO | Paired difference and 95% interval |
|---|---:|---:|---:|
| Full-task steps to threshold, common cap | 270,336.0 | 51,882.7 | +218,453.3 [+161,109.3, +275,797.3] |
| All training steps to threshold | 270,336.0 | 150,186.7 | +120,149.3 [+62,805.3, +177,493.3] |
| Training seconds to threshold | 29.3 | 22.0 | +7.3 [-0.2, +14.5] |
| Return before full training | -384.1 | 235.6 | -619.7 [-790.5, -487.9] |
| Return after 98,304 total training steps | 18.3 | 235.6 | -217.3 [-259.0, -171.6] |
| Return after 98,304 full-task steps | 18.3 | 264.9 | -246.6 [-279.9, -209.8] |
| Final score after equal total training | 266.9 | 270.9 | -3.9 [-26.2, +12.3] |
| Final positive landings (%) | 94.8 | 95.0 | -0.2 [-5.5, +3.6] |

Differences are scratch minus curriculum. Positive step or time differences favor the curriculum. Negative return differences favor the curriculum. Intervals use 20,000 paired bootstrap resamples of training seeds, conditional on the same set of test starts. They exclude variability from redesigning the lessons.

Before any full-task updates, the saved combinations averaged 231.4 points on a separate 100-start check, with 84.3% positive landings. 8 of 12 combinations averaged at least 200. These extra episodes used another set of starts after the strong initial results were observed.

The common full-task cap is 491,520 steps. At that point 12/12 scratch policies and 12/12 curriculum policies had qualified. At the full budget of 589,824 total steps 12/12 scratch policies had qualified.

The change in full-task steps was -80.8% on average. Counting the lessons, the paired mean saving was +120,149 steps (+44.4%). Across the pairs, the curriculum finished earlier in 10, later in 1 and at the same checkpoint in 1.

Specialist training and combination took 15.1 seconds per run on average. The one-time Astra call took 261.6 s and is separate. Logged training times exclude evaluation, process startup and simulator construction. The two cohorts ran in separate batches of 12 CPU workers. Whole batches including evaluations took 79.9 s for scratch and 89.9 s for the curriculum.

## Paired measurements

| Seed | Scratch total | Specialist full task | Specialist total | Combined before training | Scratch final | Specialist final |
|---:|---:|---:|---:|---:|---:|---:|
| 41 | 196,608 | 163,840 | 262,144 | 195.1 | 281.3 | 234.8 |
| 42 | 196,608 | 32,768 | 131,072 | 262.4 | 281.2 | 280.8 |
| 43 | 262,144 | 32,768 | 131,072 | 255.9 | 273.5 | 273.2 |
| 44 | 294,912 | 32,768 | 131,072 | 259.6 | 266.2 | 282.3 |
| 45 | 229,376 | 65,536 | 163,840 | 195.8 | 277.3 | 278.2 |
| 46 | 229,376 | 32,768 | 131,072 | 252.8 | 277.8 | 280.8 |
| 47 | 393,216 | 32,768 | 131,072 | 247.9 | 265.1 | 267.6 |
| 48 | 425,984 | 32,768 | 131,072 | 263.7 | 167.5 | 274.9 |
| 49 | 229,376 | 32,768 | 131,072 | 195.1 | 283.8 | 269.3 |
| 50 | 196,608 | 98,304 | 196,608 | 161.7 | 277.7 | 274.0 |
| 51 | 360,448 | 32,768 | 131,072 | 236.1 | 278.2 | 265.6 |
| 52 | 229,376 | 32,768 | 131,072 | 250.5 | 273.4 | 268.9 |
