# Is remembering one steering command worth a landing?

The [four-move experiment](../../../lander/adaptation/README.md#can-it-work-out-a-change-during-the-first-flight) showed that remapping after a fixed opening helped. Now let steering change mid-flight. Can a pilot distinguish a gust from a reversed jet soon enough to save the flight? Could ordinary steering already tell it everything it needs?

[Yu et al.](https://arxiv.org/abs/1702.02453) inferred dynamics from action and state histories. [Zhou et al.](https://arxiv.org/abs/1907.11740) learned probing policies. Drawing on [value of information](https://arxiv.org/abs/2102.01685), the proposed contribution is to measure what one remembered command buys a frozen controller while holding the physical probe fixed.

## One randomized pulse

Use only the eight observations and issued commands. Over the last 16 airborne transitions predict spin increments by $b+gu_{t-d}$, where buttons 1 and 3 give $u=+1,-1$ and other buttons give zero. Try gains $\pm0.04,\pm0.02$ and delays of zero or one tick. Fit drift $b$ per window and score Gaussian errors. Calibrate noise and thresholds on development starts. Swap buttons 1 and 3 only on strong evidence of reversal.

Once per flight, when a side response surprises the model but sign remains uncertain, wait for a coast above observed height 0.6 with neither leg touching. If uncertainty persists, randomly issue button 1 or 3 with equal probability ($Z=+1,-1$), then coast. Let $R_j$ be the spin increment on the pulse tick or the following tick, $j=0,1$. Across eligible histories in each test condition,

$$
2E[Z R_j]=E[R_j(+1)-R_j(-1)].
$$

Carry terminal spin forward if the second tick is missing. Random assignment after eligibility breaks the link between gusts and command choice. This estimates the average response to changing buttons. A single noisy pulse cannot establish the fault. Vanishing thrust makes steering sign unidentifiable. Allow abstention.

## Remove one bit

Replay each seed and command prefix, verifying that the first two arms have identical observations through the response window. Freeze the drift estimate during that window.

* **Known.** Update each model using the joint response likelihood $L(Z)$.
* **Hidden.** Use $[L(+1)+L(-1)]/2$ for that model. Keep both observations. Prevent later history updates from recovering the recorded sign. A deliberately wrong sign could itself cause crashes.
* **Passive.** Continue ordinary steering and inference without forcing either move.

Randomize hidden switch times. Include unchanged wiring, lag alone and wind plus reversal. Pair starts across all six pilots and the [existing drift correction](../../../lander/reliability/router.py). Include missed triggers and early crashes. Bootstrap starts with pilots together. Report false swaps, impacts, fuel and landings. Require positive lower 95% bounds for both known-minus-hidden and known-minus-passive landing gains before recommending probes. Useful evidence may arrive too late to repay two missed braking opportunities.
