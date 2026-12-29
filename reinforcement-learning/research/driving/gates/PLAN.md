# How the Mac screens a batch

## The unit of comparison

A candidate is one state representation, update, step size and access mode. Train every seed from a fresh model. Pair seeds and test disturbances within each gate. New gates use new seeds. Remove a candidate as soon as it fails. Compiling and testing alternative actions after the final gate is limited to confirmed entries. Every candidate, including the eliminated ones, appears in [the index](candidates.csv). Each gate's recorded decisions are in [round one](results/gates.csv) and [round two](results/final.csv).

The eight alternatives for encoding 105 observable states are a table, a table with reflected updates, overlapping feature tiles, a graph of adjacent state bins, eight nearest neighbors by cosine or radial distance, and a 16-unit tanh network with and without reflected updates. The geometry is supplied. The graph uses fixed one-hop smoothing, distinct from the [trained attention experiment](../../memory/). The kernels use normalized weights. The dense net has separate initialization and gradient scaling. This deliberately small sweep does not optimize each family to exhaustion.

The 12 updates in [cup.cpp](cup.cpp) include Q-learning, expected SARSA, a current reward target, two action-gap penalties, several learning-rate schedules, a clipped error, a rule mixing in the preceding error at that state and action, and one damped by changes in error. The short-discount and immediate-reward decay rules came from [the earlier search](../). Each gets rates 0.14, 0.40 and 0.85 and either chosen actions or all three. This gives 8 × 12 × 3 × 2 = 576. The 12 updates are hypotheses. They do not constitute 12 discoveries.

## Elimination gates

All scores below are percentages of ticks. Centered means at most one position unit from center. Going beyond three units resets the position and velocity. An update budget counts transitions including alternatives. The three-action version follows only the action it actually selected. It observes up to two alternatives with the same slip, wind and road curvature.

| Gate | Independent seeds | Admission rule |
|---|---:|---|
| Sanity | 1 | Finite values within absolute bound 150, at most 4 KiB of learned coefficients. |
| Basic | 4 | At least 79% centered after 1,024 transitions on familiar roads. |
| Unfamiliar | 9 | After 1,536 prior transitions, at least 83% centered on new roads with at most 4.5% off road. |
| Practice | 12 | After 512 target transitions, beat 512 fresh by at least 1.5 points and stay within 2.5 points of 2,048 fresh or better. |
| Retention | 12 | At most 2.5 points lost on the prior road and at least 84% on the new one. |
| Reversed | 12 | After 1,536 target transitions with reversed steering, at least 74% and no more than 7 points behind fresh. |
| First audit | 32 | Unseen tracks. At least 82% on arrival, 84% after practice, 1 point gain over fresh 512, within 2.5 points or better versus fresh 2,048, at most 4% off road, at most 2.5 points forgotten, at least 74% reversed. |
| Short | 36 | Cut the lesson to 768 and the target budget to 128. Require 81.5%, a 6.5 point gain over fresh 128, and a loss of at most 1.5 points versus fresh 896. |
| Switch | 36 | At least 70% with steering reversed after 384 target transitions on a separate copy. |
| Rank | 72 | Keep the top five by 0.25 × arrival + 0.35 × adjusted + 0.40 × reversed − 1.5 × off road. Freeze order. |
| Final exam | 192 | Fresh seeds and tracks. At least 81% adjusted, 6 points over fresh 128, within 1.5 points or better versus fresh 896, at most 4.5% off road and at least 70% reversed. |

The first seven gates were set before the initial run. The last four were added as a new screening round after 207 designs survived. The new tests use different track constants and fresh samples. The final audit uses three ordinary and two reversed tracks. It repeats the normal practice and switch tests independently. With synthetic examples and repeated selection, treat intervals as descriptive. There is no global optimality or novelty claim.

## Where the next batch should go

1. **Separate selection pressure from performance.** Keep both improvement over scratch and absolute performance in the report. Freeze a second track family with action delay before extending the search. Include simple feedback and a planner given the dynamics.
2. **Test the same principle in another domain.** Carry over the update formula and the criteria for retaining data. Relearn the body-specific weights. An entry only earns a cross-task label after beating matched controls on independently generated problems outside steering.
3. **Price a lifetime.** Test many transfers from the original checkpoint. Compare one fixed source, a continually changing agent, external notes and offline updates. Require better performance on genuine new tasks and track old-task losses. Charge for memory selection, corrections, all checks, training and the initial search.
4. **Screen for expensive GPU work.** Only send a candidate to a larger simulator when it beats a cheap control or solves a distinct failure mode. Then compare equal-time and equal-data scores against the baseline, publish misses and keep hardware deployment separate.

The runner is a bounded batch. Rerunning a fixed seed list reproduces a result. Add new operations in the same order in the candidate generator, promotion step and follow-up, and use fresh gate specifications for a new study.
