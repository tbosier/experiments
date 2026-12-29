# Can a pilot tell when its controls change?

**Three steering responses raised landings from 0.23% to 41.16% after a surprise reversal.** The same six PPO pilots flew with and without a small memory of their commands. All six improved. This is a change in what a frozen pilot does during one flight. It takes **zero training updates** and adds **nine bytes of array data per active flight**. The pilot forgets the change at reset.

The most useful result for transfer came from the scratch comparison. An agent that had practiced several worlds landed more often on weak thrust on average. When we also reversed steering, the specialists trained directly on weak thrust adapted sooner and landed more often.

[Five research proposals and Opus reviews](REVIEW.md) · [Decision rules](PLAN.md) · [Reproduce](REPRODUCE.md) · [All outcomes](outcomes.csv) · [By pilot](pilots.csv) · [Paired gains](paired.csv) · [Time and actions](costs.csv)

![Paired changes for each pilot and training seed](comparison.svg)

## What the pilot actually remembers

Imagine pressing the same steering button as usual. The craft starts turning the wrong way. A gust could do that once. Three convincing responses in a row cause the controller to swap the two side buttons. Three convincing responses in the original direction switch it back. The pilot never gets told which fault occurred.

[The implementation](sign.py) assigns $u_t=+1$ to button 1, $-1$ to button 3 and zero to the other buttons. It uses the command actually sent. For each completed airborne step it computes

$$
v_t = \mathrm{sign}\big(u_t(\omega_{t+1}-\omega_t)\big).
$$

Ignore non-side actions and changes in spin of at most 0.012. Count consecutive **informative** readings of the same sign. A conflicting reading starts a new count. Freeze at leg contact. The controller has no permanent notebook. Its arrays hold the previous spin, two command codes, a signed count and two flags. The count excludes Python objects, scratch arrays, constants and the existing [drift correction](../../lander/reliability/). No neural weights were added.

**A failure you can reproduce.** Alternate the two side buttons perfectly after priming the queue. A one-tick delay then makes every response look reversed. The three-reading rule confidently chooses the wrong mapping on the third informative tick. Both eight-tick estimators and both filters hold in this example. The simple rule passed the game benchmarks but failed this ambiguity test. It is a cheap comparator with a known blind spot.

## How much did that help?

We hid the reversal at a uniformly sampled tick from 35 through 84 in wind. Half of the primary flights also acquired a one-tick delay. The control was the same frozen pilot with the same one-coast opening and the same correction for drift. A diagnostic pilot was given the current steering sign, while still having to fly the craft.

| Wind condition | Paired flights | Drift only | Three readings | Given the sign | Median ticks to first remap |
|---|---:|---:|---:|---:|---:|
| Reversal | 3,072 | 0.13% | 44.24% | 64.58% | 6 |
| Reversal with one tick of lag | 3,072 | 0.33% | 38.09% | 68.10% | 8 |
| Primary, equally weighted | 6,144 | 0.23% | 41.16% | 66.34% | — |
| Reversal and lag, normal again after 65 ticks | 768 | 0.78% | 35.03% | — | 7 |
| Reversal with two ticks of lag | 768 | 0.65% | 34.38% | — | 8 |

On the primary comparison, **2,519 losses became landings and four landings became losses**. That gives +40.93 percentage points with a paired 95% interval of +38.82 to +43.03. The 6,144 pairs cover 1,024 distinct starts, each tried by all six pilots. We used 10,000 bootstrap draws within conditions, keeping pilots together for each start. These intervals describe start variation for these pilots. No correction for multiple comparisons was applied.

The large improvement starts from near-total failure. Even with correction the pilot still suffered 2,984 hull impacts, 531 escapes and 100 timeouts in the primary test. Giving it the true sign bought another 25.18 points on average. In the restoration test 469 of 768 flights registered both mappings before contact or termination. Median return time was 11 ticks counting misses as infinite.

On 768 calm starts, landings stayed at 91.80%. In wind without a change they stayed at 61.46%. There were zero false remaps in each of those sets and one in 768 flights with delay alone. Identical outcomes on these samples give limited information about rare failures. This is a game benchmark. Success means termination with a +100 reward, which can occur away from the center of the landing pad.

## Prior experience versus scratch

Use the same rule on both sets of actors. Each arm gets the same 128 fresh starts per pilot and condition. These episodes have no wind and 18% less main thrust. The reversal has no added delay.

| Per actor, means across six seeds | Prior sequence on arrival | PPO from scratch on weak thrust |
|---|---:|---:|
| Weak engine alone | 84.51% | 73.57% |
| Weak engine and hidden reversal | 50.13% | 70.57% |
| Median time to first remap on reversal | 13 ticks | 5 ticks |
| New PPO updates for this study | 0 | 0 |
| Earlier GPU training | 7.33 s | 13.89 s |
| Earlier game actions | 207,531 | 283,989 |
| Earlier PPO updates, different sizes | 74.67 | 69.33 |
| One actor, FP32 weights | 19,984 B | 19,984 B |

The sequence practiced steering, throttle, ordinary flight, higher gravity, wind and their combination. It had no weak-engine practice at the measured checkpoint. Scratch trained directly on weak thrust. Four of those six pilots reached the earlier target and two used the full budget. Neither group trained on the hidden reversal. Without swapping, only 3.52% of prior-sequence and 0% of scratch flights landed after reversal.

The +10.94-point average on weak thrust hides substantial variation. Only two of six paired seeds favored prior training. With the added reversal, five of six favored scratch, with a mean advantage of 20.44 points. On ordinary weak thrust, the specialists used side jets on roughly 43% of their ticks versus 16% for the prior sequence. Frequent steering could give the detector earlier evidence. The pilots also differed in other ways, so the experiment cannot identify that as the cause.

**Training time and inference are separate.** The endpoints here have different scores. In the [earlier weak-thrust qualification comparison](../../lander/adaptation/REPORT.md), the sequence needed **8.67 more PPO updates in 1.73 s** versus **69.33 in 13.89 s** from scratch. Including previous lessons brought it to **9.05 s versus 13.89 s**, about **1.53×** as fast under the original cap and stopping rule. The current study provides no training speedup estimate for reversal. It compared on-the-fly decisions with fixed weights.

## What got cut?

These are **development** scores for the same 576 trials per fault. Only the three-reading rule proceeded to the primary comparison. The score averages both fault conditions. False alarms count any mistaken sign change in a flight with ordinary wiring.

| Method | Landing rate | Wind false alarms | Delay-only false alarms | Disposition |
|---|---:|---:|---:|---|
| Three informative responses | 41.75% | 0% | 0% | Confirmed on new starts |
| Minimum eight-tick error | 53.39% | 37.85% | 50.52% | Failed false alarms |
| Weighted agreement | 53.13% | 0.52% | 9.20% | Failed false alarms |
| Four-state hidden Markov model | 52.60% | 0% | 0% | Missed incremental gain |
| Same modes with a torque estimate | 52.60% | 0% | 0% | Missed incremental gain |
| Two identical side commands | 49.22% | 0% | 0% | Missed incremental gain |

The extra three-point requirement compared the filters with both eight-tick selectors **even though those selectors failed on false alarms**. This matters. The simpler Bayesian filter gained about 10.85 points over three readings in development and showed no false alarms there. We kept the specified cutoff. The data leave open whether this filter would win a fresh comparison based on both recovery and false alarms. [The second review](REVIEW.md) also explains the failed single-response rule.

The [eight-tick rescue critic](rescue.md) was a different experiment. It learned when to change the pilot’s inputs once during descent. On 1,536 held-out source flights it went from 84.64% to 85.55%, saving 53 landings and spoiling 39. That missed both five-point gain thresholds. Even a constant per-height predictor had lower error. We stopped before the proposed sudden-thrust test.

## Compute and reuse

The MacBook ran four low-priority workers with serial Box2D environments and batched NumPy inference. [Measured stages](costs.csv) used **79,407 episode executions, 21,828,615 game actions and 111.61 seconds** summed over batches, including regenerated trajectories and rescue branches. These are repeated simulations of shared starts. This excludes initial calibration (40 short traces, 1,920 actions), prior GPU training, code and model review, transfers and report generation. The rescue fit took 0.082 seconds after 27.56 seconds collecting data.

On identical calm trajectories the pilot itself used 1.58 microseconds of worker time per live tick in batches of up to 64, rising to 2.01 with the rule. This is batched throughput. It does not measure single-command latency. [The archived actors](../../lander/adaptation/results/) and the new [coefficients and raw records](results/) let the next study reuse both stages without training a pilot again.
