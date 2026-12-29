# When should a pilot reverse its steering?

Suppose the pilot alternates left and right. Once the queue is primed, a working thruster delayed by one tick produces exactly the same sequence as an immediate reversed thruster because $u_{t-1}=-u_t$. Repeating a command or coasting breaks the symmetry. **A useful memory can tell us which transition to watch. It cannot identify the wiring from an ambiguous history.**

## What the animals did

* [Larval zebrafish](https://pubmed.ncbi.nlm.nih.gov/22622571/) adjusted motor output when experimenters changed how strongly fictive swimming moved a visual scene. Infer action effects from ordinary movement.
* [Bengalese finches](https://pubmed.ncbi.nlm.nih.gov/29154128/) generalized pitch learning across song sequences, yet learned opposite changes to one syllable under conflicting instructions. Circuit inactivation implicated a forebrain pathway in context-specific bias. Keep incompatible corrections separate.
* [Rhesus monkeys](https://pubmed.ncbi.nlm.nih.gov/19423820/) sometimes took a guaranteed small reward on difficult motion judgments. Measure when declining an override helps.
* In rats, [sounds biased hippocampal replay during sleep](https://pubmed.ncbi.nlm.nih.gov/22941111/). Separately, [suppressing post-training ripples impaired spatial memory](https://pubmed.ncbi.nlm.nih.gov/19749750/). Whether selecting particular examples improves control is an engineering hypothesis.

## Proposed controller

Record issued side commands $u_t$ (+1 for action 1, −1 for 3, zero otherwise) and observed spin $w_t$. With $r_t=w_{t+1}-w_t$ and backward difference $\Delta$, score four models for sign $s=\pm1$ and delay $d\in\{0,1\}$ over the last 16 completed airborne transitions.

$$
L_{sd}=\sum_t\min\{9,[(\Delta r_t-sg\Delta u_{t-d})/\sigma]^2\}.
$$

Differencing cancels constant external torque but amplifies noise. Start with [the earlier spin gain](../../../lander/reliability/router.py) $g=0.04$. Estimate noise scale $\sigma$ on development flights. Swap actions 1 and 3 only if the best reversed score beats both positive models by more than 9 and passes a development-calibrated absolute fit check. No single summand can supply that margin. Otherwise pass the pilot through. Clear evidence at contact and reset. A swap addresses sign alone. Delay can still cause a crash.

**During sleep**, replay 32 pairs of windows with similar commands but opposing spin responses. Refit positive gain magnitude by minimizing the sum of each window’s best model loss. Keep signs separate during scoring. Learn which transitions to trust by replacing $\sigma$ with the root mean squared prediction error for each three-command pattern. Predict each transition using only prior evidence to select the model. Fall back to the original scale for rare patterns and floor estimates at half that scale. Accept the fit only if prediction improves on independent flights without increasing false swaps. Restart without the windows to test what survived.

## What could disprove it?

I checked the arithmetic with $g=0.04$, $\sigma=0.01$, constant drift and no noise. For `− + − + − +`, both signs scored zero. Appending `+ 0 + −` gave the wrong sign 27 and the correct sign zero under either wiring described above.

On a MacBook simulate $r_t=sgu_{t-d}+b_t+\epsilon_t$ with gusts, noise and hidden A → B → A switches. Require abstention on ambiguous prefixes. Compare a one-step sign test, no sleep, equal-budget random replay and known wiring.

Then run all six frozen eight-input PPO pilots in Gymnasium LunarLander on paired fresh starts. Hold out reversal plus wind, delayed commands and asymmetric thrust. Delay and reversal are supplied hypotheses. The controller sees no fault label or switch time. Include unchanged flight and [existing drift correction](../../../lander/reliability/) controls. Report recovery time, false swaps, abstentions, landings, impacts, bytes and compute. Reject replay if it only improves prediction or harms familiar flights.
