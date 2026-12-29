# Did the old pilot remember, or did the notebook teach?

[Results](REPORT.md) · [Plan](PLAN.md) · [Confirmation settings](protocol.json) · [Exploratory extension](FOLLOWUP.md) · [Previous study](../return/)

The question is whether prior experience changes what a student can learn from the same teaching examples. A poor score at the start tells us that the agent cannot currently perform the task. It leaves open how much it could reuse.

## What changes between students?

A student has nine inputs, two 64-unit tanh hidden layers and five outputs. The eighth sensor is followed by a supplied task cue. For LunarLander the cue is zero and the policy selects the highest of four landing scores. For Drift Relay the cue is two and a positive fifth output fires the engine. The 5,125 FP32 parameters take 20,500 bytes. Every student can update all its parameters during rehearsal.

| Student | History before receiving the same notebook |
|---|---|
| Former lander | Learned to land with PPO, then spent 3,072 supervised updates imitating flight alone. |
| Flight practice only | Started from random landing weights and received the same amount of flight instruction. |
| Fresh network | Starts from those random weights without prior flight practice. |
| Reset landing outputs | The former lander with just the 256 landing output weights and four biases replaced by the fresh network's values. |

The prior flight phase trained shared layers through the fifth output. The four landing outputs had zero gradient in that phase. We verified that their parameters were unchanged. Resetting them changes their scale and their content together. A difference after resetting would not identify which mattered.

During “sleep” there is no simulator feedback. One example has eight FP16 observations and four FP16 teacher logits. We generate logits at the initial FP32 observation before rounding the pair. A 256-note notebook costs 6,144 bytes. A notebook of 64 costs 1,536 bytes. Another of 16 costs 384 bytes. Files and the research archive contain additional metadata. The student, flight teacher, synthetic inputs and optimizer occupy additional memory during training. The final student can act after discarding the notes, teacher and optimizer.

One update uses 256 landing examples, repeating each the same number of times, plus 256 fresh synthetic flight observations. Every student uses the [same imitation losses](../../src/relay_sleep.py) with temperature two and a penalty on logit differences. The optimizer is Adam with learning rate 0.002 decaying linearly to about 0.00016 over 3,072 updates. At step 512 the student has seen 131,072 landing-example presentations. Separate students in a GPU batch have separate weights and moments. The loss sums per-student means. There is no gradient averaging across students.

## Three comparisons

### Same archived notebook, different student

The [first comparison](../../src/selection_replay.py) reuses the six [original notebooks](../return/notes-41/) from seeds 41–46. For each seed, we also retained its landing weights from before flight, its initial random network, and its flight-only weights from before recovery. The original flight PPO teachers descended from landing skills. Their actions could indirectly carry landing information even to a new student.

We extracted these six flight teachers from the original [Drift Relay](../../relay/) checkpoints. For the flight-practice control we recreated the original synthetic training stream with its original twelve-lane shape and used the first six lanes. During recovery the common flight target comes from the archived flight-only copy of the former lander. We checked the former lander's weights at steps 512 and 3,072 against the previous experiment. Two negative controls omit the landing loss or rotate the 256 target vectors by 127 positions. This keeps the unordered sets of observations and labels intact.

### Choosing what to keep

For the six-pilot screen we produced two sets of 4,096 candidates per expert. The first came from 256 successive greedy actions in each of 16 Gymnasium environments with resets after endings. We retained all observations, including approaches that failed. The second used the [original synthetic distribution](../../src/relay_sleep.py), which deliberately emphasizes approaches near the ground. The synthetic states do not have to be physically reachable. Comparing the two distributions tests a source of human-supplied knowledge.

The [selection code](../../src/selection_pick.py) sees the old behavior before training on flight. For the historical screen we reconstructed this ordering using the stored pre-transfer expert. In the fresh experiment we saved every notebook before any landing student saw a flight example. The independent flight teachers could be trained separately in advance. Only the chosen examples, student and common flight targets are passed into each [rehearsal loss](../../src/selection_train.py). Neither training rewards nor evaluation starts enter selection. The task boundary and the memory budget are supplied. This is automatic subset selection using a fixed rule. The agent has no learned controller for deciding when to sleep.

- **Random** takes a uniform sample without replacement.
- **Balanced** interleaves a random ordering of examples from each available action. When one runs out, the remaining actions fill the budget.
- **Most unstable** ranks decisions by how many of 16 temporary copies choose a different action. Each copy adds Gaussian noise to its two hidden weight matrices, scaled to 5% of each matrix's root mean square weight. Ties retain collection order.
- **Coverage** uses the final hidden activation of the original landing policy. Two examples with different preferred actions have zero similarity. Otherwise similarity decays as a Gaussian of their hidden-state distance, with the median positive pairwise distance as bandwidth. We repeatedly pick the example that most increases the sum of similarities between each candidate and its closest representative.
- **Weighted coverage** multiplies each candidate's contribution to that sum by one plus its fraction of changed decisions. An unstable decision can have at most twice the weight. [The plan](PLAN.md) gives the equations. Instability measures sensitivity under a particular disturbance and says nothing directly about the cost of an incorrect move.

A smaller notebook is a prefix of a longer selection order. Both random methods use five draws, paired through the same random permutations. Instability uses one fixed perturbation seed per pool. The screen scores all 5 rules × 3 sizes × 2 candidate sources at step 512, plus the matched history control on 64 random gameplay examples. We also preserve actor checkpoints at steps 64 and 3,072. Unscheduled landing tests in the raw arrays are marked with NaN.

### Independent training histories

For confirmation we used 32 fresh pairs, seeds 201–232. We fixed that compute budget before viewing their results. The six-pilot variability was larger than the ten-point assumption in the plan. The budget does not guarantee 80% power for a five-point improvement. Interpretation relies on the reported intervals.

- Each [new landing pilot](../../src/selection_lessons.py) learned the two simplified [control lessons](../DESIGN.md) with batched CUDA PPO, 49,152 actions per lesson, then took a fixed 65,536 actions with discrete LunarLander-v3 PPO. These 16 full-game updates are shorter than the 120 updates in the original pilots. This tests a different stage of experience. We kept all pilots regardless of starting proficiency and compare their intact scores in the separate-pilot reference.
- A fresh [Drift Relay teacher](../../src/relay_ppo.py) learned independently with 262,144 actions of PPO, using the original scratch architecture and tight 0.10 beacon tolerance. The [flight-only transfer](../../src/selection_prepare.py) taught three shared networks and a compact flight specialist with identical targets. Two shared networks supply the paired histories. The third began with a separate random initialization and serves as the shared, frozen source of flight answers during recovery. This avoids favoring a student by giving it its own flight targets.
- The fixed primary comparison is weighted coverage versus uniform sampling with **64 gameplay examples at 512 offline updates**. The history comparison uses the same five random notebooks for the former lander and the flight-only student. Plain coverage isolates the value of perturbation weighting. We added an [exploratory comparison](FOLLOWUP.md) at 16 gameplay examples and gave the flight-only students both weighted sizes too.
- We also compare all four students on 256 random synthetic notes per pilot at zero, 64, 512 and 3,072 updates. The same single draw goes to every student within a seed. We included two [exploratory checkpoints](FOLLOWUP.md) at 128 and 256 updates for both the archived and fresh pilots. We did not run the larger full selection grid a second time.
- We evaluated two [references](../../src/selection_reference.py) separately. An intact lander plus a compact, separately distilled flight pilot costs 19,984 + 412 bytes. A second reference keeps the full landing teacher and can query new synthetic situations instead of using a fixed notebook.

## Evaluation and uncertainty

The original notebooks, six-pilot selection screen and fresh comparison have disjoint test sets. Within a comparison we reuse 100 held-out starts per pilot, two separate validation sets of 16 starts, and 512 held-out flight courses across all conditions. The references share the fresh test sets. No score picks a checkpoint. Landing success means Gymnasium returns +100 on the terminal step. The reward check requires a mean return of at least 200 on both validation sets. Completing all 12 beacons counts as a flight success. The descriptive “both ≥90%” column counts students achieving that rate on both tests at the same checkpoint.

We average notebook draws within each pilot, then subtract paired pilot means. The [analysis](../../src/selection_results.py) resamples entire pilot pairs 10,000 times with replacement and reports percentile intervals. The sampling unit is the independently trained pilot. Intervals are conditional on these shared test cases. Secondary comparisons have no multiplicity adjustment. A difference whose interval covers zero does not by itself establish equivalence.

We time stages with GPU synchronization. The 5090 ran network training and inference. Box2D scored every tested state using one low-priority CPU process. Other workloads were active. Notebook selection had access to a temporary pool, hidden features and a full pairwise similarity matrix. The byte limit applies to stored reminders between tasks. It excludes the temporary selection workspace. No expensive external lookup occurs when playing with the final student.

These results address supervised recovery after learning flight by imitation. Direct PPO on flight, discovering task boundaries and longer sequences of unrelated games remain open. The [previous return experiment](../return/) compares online PPO and rehearsal, which have different information available.
