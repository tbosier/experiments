# Which prior experience helps on a different road?

The MacBook Pro ran **576 designs through 11 elimination gates**. Four passed. Training saved practice on the new road. The same budget spent entirely on the new road gave similar scores. That makes reuse of the original lesson the important economic question.

[Open the offline interactive leaderboard](https://github.com/tbosier/experiments/releases/download/rl-transfer-lab-v1/tournament.html) · [Read the numbers](REPORT.md) · [Every candidate](candidates.csv) · [Gate contract](PLAN.md) · [Weights and raw data](https://github.com/tbosier/experiments/releases/download/rl-transfer-lab-v1/road-gates.tar.gz)

## What survived?

* **431** ranked first in selection. It spreads an update across nearby positions and velocities using a radial kernel. Its learning rate declines until the ninth visit, then stays constant. It scored 88.20% on arrival. With 128 new transitions it scored 87.73%, against 79.61% from scratch. Spending the full 896 from scratch gave 88.34%.
* **317** uses the direction of a normalized state vector as a key. It was the only spherical finalist. It scored 88.42% immediately, then 88.23% after 128 new transitions. Fresh training scored 81.40% with 128 or 88.31% with 896. The average improvement over the equally expensive fresh learner was −0.08 points, with a paired interval from −0.36 to +0.21.
* **418 and 401** combine radial features with clipped or adaptive updates. Both passed. Candidate 364 had a good absolute score but missed the cutoff because its own scratch version was already strong. Read absolute scores alongside the binary verdicts.

The final exam gave each method 192 independent training seeds, paired across the five designs. Centering is a fraction of discrete simulation ticks. A car can drive off the edge, reset and earn credit again. The plane has no traffic, obstacles, perception or real city data. This is a small test of control transfer.

## What did counterfactuals buy?

Every finalist trained on three possible actions from the same state. We counted all three transitions. In a follow-up on 256 new roads we switched those alternatives off, then restored them with independent disturbances. Candidate 317 went off road on 1.79% of ticks with ordinary training, 1.08% with shared disturbances and 1.32% with independent disturbances. For the original first-ranked design the difference in centering between shared and independent noise favored independent noise by 0.27 points. [All four paired comparisons](REPORT.md#switching-off-simulator-branches) show why it matters to separate action coverage from shared noise.

A simple feedback rule centered 90.72% of ticks and went off road on 0.99%, beating all four learned approaches in the normal-direction follow-up. Reversed controls cut it to 34.53%. The learned controllers also scored around 35% before adaptation. Access to simulator branches did little to prevent this failure. The test supplies the equations for generating potential outcomes. It does not establish that the agent can infer the causal structure of a real car.

## Run another batch

With Apple Clang or compatible C++17, Bash and Python 3.10+ from this directory, use a fresh directory name. The default is four worker threads at reduced priority.

```sh
bash run.sh runs/new-batch 4
```

Open `runs/new-batch/tournament.html`. The runner compiles, tests and evaluates each surviving configuration, checks every candidate's admission to the next gate and returns an individual CSV, a readable report and the interactive table. To reproduce the published summaries from saved records only, run `python3 report.py`. The benchmark is deterministic given the compiler and floating-point behavior. Fine timing depends on the machine. The full Mac recheck reproduced the per-seed audits and follow-up outcomes.

The two screening runs took 1.99 and 1.06 seconds on the Mac, then 0.485 seconds for the follow-up. Compilation, report generation, file transfer, the separate [program search](../) and the subsequent reproducibility check are extra. Times of individual candidates overlap under concurrency. All four confirmed policies have 1,260 bytes of FP32 trainable coefficients. Continuing training also uses per-action visit counts and recent errors, 2,520 additional bytes in the reference code. The deterministic basis can be regenerated. The release saves compiled action values for all 105 states, suitable for inference. Resuming training requires rebuilding the internal state from seeds.

This is an exploratory tournament. The harder second round was added after seeing the count that cleared the first round. No entry was reinstated. Changing the test suite or its difficulty is a new experiment.
