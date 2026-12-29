# Proposed first study

**Can experience reduce unnecessary diagnostic actions in unseen environments while preserving task success?** Freeze this protocol and the generator before the confirmatory runs. The budgets below are proposed design choices. No robot training has been run for this plan.

## 1. Start with an exact answer

Build a small batched dispenser environment on the GPU. The agent observes the requested amount, measured fill level, last command and elapsed time. Actions are press, release, wait and finish. A release may leave water in flight. The test starts with a cup under the nozzle. No arm or camera is needed for this part.

The simplest case has a 250 mL cup and a 200 ± 5 mL target. The two possible residual amounts are 5 and 25 mL. They are constant within an episode. The only way to tell the valves apart in the ambiguous case is to release once and observe what happens. We assume perfect observations and a feasible restart for [the exact reference](pour.py). In the learned version we will also test noisy level readings, discrete actions, variable tails and a cost for each restart.

Let $p$ be the probability of the larger tail. With disjoint acceptable stopping ranges and unit loss for a miss, the least possible loss from one stop is $\min(p,1-p)$. A perfect check costs $c$ and eliminates the miss. Check precisely when $c < \min(p,1-p)$. If the ranges overlap, one stop suffices. We will verify the learned simulator against this discrete limit before adding noise. The limit applies only to the stipulated observation and action model.

## 2. Learn the decision, then learn what to retain

Let $h$ represent what the agent has seen. Let $b$ be its belief over possible dynamics, including an unknown case. Let $R(h,b)$ be the predicted minimum expected remaining task loss if we commit to a skill now. For a proposed diagnostic action $u$ score

$$
G(u)=R(h,b)-C(u)-\mathbb E_{y\mid h,b,u}\big[R(h',b')\big].
$$

The action changes both the body state in $h'$ and the belief $b'$ through its outcome $y$. $C$ charges only extra effort, delay and immediate losses outside the remaining cost. Compare to continuing the task normally for the same time. Choose the largest positive gain among allowed actions. Otherwise keep going. In a noisy setting this is a short-horizon approximation. Compare it to maximizing information gain, which might spend time distinguishing two valves that call for the same action.

**Candidate invention.** Train a small network to predict the difference in subsequent loss between testing and continuing. During simulation, branch from the same state with shared future disturbances. One branch probes, one continues, and a third makes the same probe but hides its answer. This separates the mechanical effect from the informational benefit. Count all branches as training data. Give the competing learners the same interaction budget. At deployment the network sees only past observations, commands and the candidate action. Branching and hidden simulator state are unavailable.

After an encounter consider four choices for a stored fact or correction.

1. Forget it.
2. Keep a local estimate with uncertainty and a way to invalidate it.
3. Update a shared predictor or a small policy adapter.
4. Keep a local exception and update the shared rule.

Estimate how each choice affects **future decisions** by replaying a bounded development sample of return visits and new environments. Favor the least expensive choice that preserves performance. Compare against keeping recent records, high prediction error, infrequent events and uniform replay. Charge for all candidate fitting, branch simulations and selection. If the selection process costs more than it saves, report the break-even number of future uses or that none was observed.

The connection to Bayesian model simplification is decision-specific. Two distinct parameter values can imply the same good action today. Keep uncertainty about the difference if it could change what to do with a smaller cup tomorrow. We can test that rule by changing the target tolerance after consolidation. This is an analogy to eliminating nuisance variables, with no dependency on a particular compiler.

### Initial architecture

Use a small recurrent network for the observation history and a shared prediction head for the next measurement. Compare against an explicit posterior over valve hypotheses with the same history. Feed the belief, uncertainty, target and current observation to an actor and critic. Keep the actuator policy fixed during first attempts. Let a separate small network choose between continuing, making a diagnostic move or requesting a known skill. Include the risk of dropping the cup or falling in training and report those outcomes separately.

Record a short transition around each decision, the model version, the prediction error, eventual outcome and whether a check changed the chosen action. Offline, fit the candidate predictor or adapter on the retained records and distill only changes that pass a replay test. Reject a candidate that regresses on older validation tasks beyond a predefined margin. Use the same actual transitions and the same memory budget when comparing rehearsal with distillation.

## 3. Construct an honest lifetime

* **Before the stream**, learn simple press, state estimation and stopping behaviors. Use a fixed common pretraining set. Log its full cost. Hold out entire mechanism families or parameter combinations and separately hold out random starts.
* **In the stream**, for each of 12 stages draw an unseen dispenser. Evaluate the first attempt with a private clone. Then allow one real episode of experience, branch the saved history into the memory treatments, reset the process and test a return visit and a new but related device. Only the assigned learning experience enters persistent state. Evaluation episodes never enter memory or influence model selection.
* **Across streams**, permute difficulty and device order. At each stage give a fresh agent, the original pretrained agent and the evolving agent the same independent exam environments. Compare them on the same stage. An easier task in month twelve cannot establish a learning trend.
* **Surprises** include unchanged equipment, a replaced valve that looks the same, familiar appearances with unrelated dynamics, unfamiliar appearances with familiar dynamics and an intentionally indistinguishable pair. Keep the first-try results for the identical pair separate. There is no transferable identifying information in a new fair random draw.
* **Cost of a visit** includes sensing, all tests, retries, physical or simulated time and any warm-up episodes. Report the fraction of successful first attempts with zero intentional tests and the fraction that required a test. Neither may include gradient updates on that target.

## 4. Comparisons in order

| Round | Conditions | What it isolates |
|---|---|---|
| A | Exact controller, fixed stop, always test, never test, information gain, predicted reduction in loss | Whether selective testing is worthwhile |
| B | Fresh PPO, pretrained PPO, frozen actor, recurrent PPO, history encoder with a frozen actor, our candidate | Benefits from initial weights, past observations and deliberate probing |
| C | No persistent state, bounded lookup, replay and fine-tuning, offline distillation, combined memory, and a same-capacity model trained jointly on all earlier tasks | What survives a restart and the cost of keeping it |
| D | Same recorded experience for a fresh model and a pretrained model. Same total interactions for counterfactual and ordinary learners. Transfer actor only versus actor and critic. | Teaching data, extra simulator access and value reuse |

Run A before spending money on B. Use PPO to keep continuity with the earlier tests. Add an off-policy fine-tuning baseline where replay is important. A plain feedback controller and an explicit Bayesian filter remain serious competitors. For the joint baseline, exclude future tasks. If the full task set is known in advance, report that as a separate upper reference.

Start with three development seeds. Freeze loss weights, tolerances, family splits and stopping rules before a comparison on at least 12 new paired training seeds. Use validation starts to choose checkpoints and separate test starts. For the adaptation test, check every four updates through 128 for at least 90% success on the solvable noisy suite. Use 256 validation episodes and 512 test episodes per seed. If no practical method can reach the criterion in development, revise it **before** the new seeds. Report all misses at the cap and the full learning curves.

## 5. What would count as progress?

The main comparison is against the best validation-selected, matched-budget baseline on **unseen** dispensers. Seek at least 20% fewer extra releases, an absolute success loss below one percentage point and no measurable increase in overflow. These are research targets. Estimate paired 95% intervals over independent training seeds, and show the worst family, absolute failure counts and per-seed results. A wide interval is inconclusive. Never interpret zero observed failures as a safety guarantee.

Report separately the following quantities.

* **After arrival** — new updates, actions, episodes and synchronized training seconds through qualification or cap. Report the qualifying fraction, independent score at selection, and speed ratio of mean capped times. If one arm passes at arrival, report zero new updates instead of an infinite speedup.
* **Total cost through stage $K$** — pretraining once plus all subsequent practice, probes, retrieval, model selection, resets, consolidation and verification. Show setup, evaluation, warm compute and wall time separately. Show comparable times per device, avoiding double-counting concurrent work. Plot cumulative cost versus restarting and versus reusing an unchanged pretrained agent.
* **Learning to learn** — at each stage measure the evolving agent's cost advantage over the original frozen starting point on matched new tasks. Fit the trend with task and order controls. Report return-visit gains separately. A constant initial advantage demonstrates transfer but says little about compounding.
* **Memory** — raw weight bytes, serialized files, temporary training buffers, persistent notes, adapters and retained teachers. Compare memory budgets of 0, 4 KiB and 64 KiB beyond the same base actor. Removing all stored notes is the test of weight integration.
* **Live operation** — control latency at the median, 99th percentile and worst case, missed deadlines, pause length and rollback count during background learning. Test in simulation first. Record where each change is deployed and whether the previous version still passes.

Advance to the robot only if the technique beats a simple rule on a held-out change. If the rule wins, use it in the robot and publish that result. In the walking extension, vary fault time without an alarm, add no-fault trials, evaluate false triggers per minute, time to detection, falls, progress, and how often the check itself caused a fall. Always retain the correct-side upper reference and matched ignored-probe control.
