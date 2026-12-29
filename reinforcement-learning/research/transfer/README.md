# Is a diagnostic pulse worth the time?

A lesson helped immediately and cost more for one new distribution. On 12 paired seeds PPO took **0.36 ms and 0.67 new updates** after the lesson, compared with **12.46 ms and 23.33 updates** from scratch. The roughly 35× target-time ratio includes runs that already passed at arrival. **Charging the lesson changed the result to 17.37 vs 12.46 ms**, about 39% more training time. Pretraining reduced extra releases from 31.53% to 21.68% with similar success. A simple model-based rule had the best utility.

[Protocol](PLAN.md) · [Report with intervals](REPORT.md) · [Validation curves](results/curves.csv) · [Test data](results/test.csv) · [Costs](results/trials.csv) · [Checkpoints](results/models.safetensors)

## What was learned?

A 250 mL cup should finish at 200 ± 5 mL. Water continues after stopping. The extra volume is either 5 mL or 5 plus a known gap. A sensor supplies the signed prior probability difference, a second feature encodes the gap, and a paint cue changes correlation between training and evaluation. Three irrelevant features vary too. The actions compensate for the low, midpoint or high tail, or perform an early release to measure the tail and top up. A controller supplies the motor skills. Readout and probe errors are each bounded by 0.9 mL. The reward is success minus 0.14 per extra release. This is a one-decision contextual bandit with four high-level actions.

The lesson used gaps of 4, 8, 16 and 20 mL. Arrival used 3, 7, 14 and 18. The other test used 2, 8, 14 and 20. Reversing the sensor on arrival is a stress test. In the usual distributions, a midpoint can cover both possible tails for small gaps. For large gaps, the rule pays to test if the probability of the less likely tail exceeds 0.14. The uncertainty-only comparator tests without using the gap. The rule scored 99.54% while probing on 25.37% of cases. Its advantage depends on knowing the observation model.

Ordinary PPO samples a single action in 1,024 independent cases. The simulator can also generate all four outcomes for each of 256 cases, either sharing the same physical draw (branch) or resampling it separately (independent). Each outcome counts once. Both exhaustive learners weight by the old action probabilities and subtract an action-weighted baseline. Shared outcomes performed similarly to independent draws. Ordinary PPO on fresh tasks was faster than either. Branching is a narrow counterfactual test with known equations. The entire range of causal RL is much broader.

## What was measured?

A 6–48–48–5 tanh network shares actor and value features. We transfer all weights and clear Adam. Each update performs three clipped full-batch passes. Simulation and learning run on CUDA. All selected source and target networks include the value head and use **11,732 FP32 bytes each**. A single file stores these networks across seeds. Setup took 2.59 s with the existing environment. Timings synchronize after blocks of four updates. Millisecond-scale totals exclude setup, testing, storage and validation. The latter has a separate column. The full study ran past selection to 128 updates for each arm, taking 11.09 s including setup.

The original 90% success-only criterion rewarded testing every time. We used seeds 21–23 to identify that issue and recorded the stricter joint gate before running 110–121. The 95% and 35% thresholds apply to validation. The test scores are independent and retain failures.

## Reproduce

Use Python 3.12, an NVIDIA GPU, PyTorch 2.14.1 with CUDA 13.0 and safetensors 0.8.0. Use a new output folder for each run. The two Python commands below use different directories. The summary command uses the research folder as the root and reads the published records by default.

```sh
OMP_NUM_THREADS=1 python trial.py --dev --out runs/development
OMP_NUM_THREADS=1 python trial.py --out runs/new
cd ..
python summarize.py
```

The [original proposal](../PROTOCOL.md) also describes a multi-step sensorimotor task. That larger version, learned physical probing, fluid simulation and robotic transfer of these weights remain open.
