# Can a robot learn when it can skip a test?

Imagine asking for water in a kitchen the robot has never seen. It can already walk, pick things up and pour. What would convince us it learned something **during this particular trip** that makes a different kitchen easier tomorrow?

We want a robot that can use familiar skills immediately, investigate a change when the answer affects its next move, and decide what to remember afterwards. Below is the original research plan and its exact toy example.

**[What if steering reverses mid-flight?](controller/)** Three observations of the side jets raised LunarLander success from 0.23% to 41.16% on paired faults. The same rule can mistake a delay for a reversal. [See the five proposals and why candidates were cut](controller/REVIEW.md).

**[First results](RESULTS.md)** cover a [576-design steering tournament](driving/gates/), [PPO transfer on Stretch](stretch/), [unscheduled knee failures](../quadruped/unscheduled/), [dispenser training](transfer/) and [linked memories and sleep](memory/). [Filter the offline leaderboard](https://github.com/tbosier/experiments/releases/download/rl-transfer-lab-v1/tournament.html).

[First experiment](PROTOCOL.md) · [Download interactive example](https://github.com/tbosier/experiments/releases/download/rl-research-plan-v1/pour.html) · [Related work](RELATED.md) · [Simulation and hardware](HARDWARE.md)

## Three questions, three tests

| Question | What the agent is allowed to change | Main comparison |
|---|---|---|
| Does prior experience make learning cheaper? | Policy weights, on a fixed schedule | Fresh PPO versus pretrained PPO. Time and actions to the same held-out standard, with and without the cost of pretraining. |
| Can it handle a new situation on the first attempt? | No weight changes, no past attempts on that target | Report a frozen reactive policy, a frozen policy with recent observations, and one allowed to test its surroundings. Count each test action. |
| Does integrating experience pay off in later environments? | A bounded record, an offline update, or both | Start from the same checkpoint. Give each branch the same experience. Clear temporary state. Compare the next unseen environment, a return visit and retention of earlier skills. |

We will also test a fourth ability, **composing familiar skills into a new sequence**. Knowing how to carry a cup and how to walk separately does not guarantee the robot can do both at once. We will reserve entire combinations, including their transitions, for testing.

## The invention to pursue

**Learn which observations are worth acquiring a second time.** A robot that already knows which action works can still be uncertain about the physics. A robot that remembers a particular kitchen perfectly can still need a test when someone replaces the dispenser.

For each decision, estimate the expected cost of acting now and the expected cost of each available check followed by the best action given the answer. Keep the cheap checks that change the outcome. Learn from both successful and failed checks. Later, learn which facts can be compressed into a general rule and which ones should stay local.

Consider two dispensers. Both deliver water at the same rate while the button is down. One adds 5 mL after release and the other adds 25 mL. The goal is 200 ± 5 mL in a 250 mL cup.

| Extra water after release | Successful stop readings |
|---|---:|
| 5 mL | 190–200 mL |
| 25 mL | 170–180 mL |

There is no overlap. With equally likely dispensers and identical observations until release, **any one-stop policy succeeds at most half the time**. That includes a very large network. In this noiseless model the robot can instead release at 100 mL, measure the extra flow, then top up to the right stopping point. Now it can succeed every time. If both tails fall within the tolerance of one shared stopping point, a second stop wastes time.

Run `python pour.py` to check the decision rule against all whole-mL stopping points in 847 cases. [Open the sliders](pour.html) in a browser. Neither is evidence about physical water.

The larger experiment asks whether an agent can learn this distinction from experience. The general rule might be that extra volume scales with observed flow times shutoff delay. A local fact might be the delay of one particular valve. With no identifying evidence, even a well-trained agent should sometimes keep testing. Reducing tests is useful only at comparable reliability.

## What gets integrated?

| Timescale | What changes | Kitchen example |
|---|---|---|
| During an attempt | Running estimates and recurrent state | Estimate the flow rate, update expected stopping volume, slow a turn if the cup tilts. |
| After an attempt | A small persistent record indexed by observations | Save the estimated delay, uncertainty, last check and whether the prediction worked. |
| During idle compute | A candidate correction to the policy or prediction model, trained on new examples plus replay | Learn how delay varies with valve design. Preserve the old controller for a rollback. |
| At a stable task boundary | Activate a tested candidate, or stay with the old version | Change versions between deliveries, with the robot supported and the cup put down. |

There is no need to close the robot's eyes to update an estimate. We will measure what can be learned with 0, 0.1, 1, 2 and 10 seconds of additional compute. A second copy can train in parallel while the control loop keeps running. The relevant latency includes verification, transfer and activation. We have no measured two-second guarantee.

The decisive test of integration is to restart the process, clear the temporary state, **remove the lookup table**, and show that the changed weights still help. The test of abstraction goes further. Give it a different valve, a new flow rate and a new cup. Beating the original model in the old kitchen alone establishes recall.

## Three parallel efforts

1. **First experiment on the 5090.** Reproduce the exact stop rule with a batched simulator. Measure how quickly a learned policy catches up, where it fails and whether preserving local estimates improves a second visit. Start with a small policy. Scale only if the analytic baseline leaves a measurable gap.
2. **Independent work on the Mac.** Construct cases where correct actions differ despite identical early observations, and cases where the correct action stays the same despite different physics. Find the cheapest rule that works, then test its weaknesses on held-out examples. The next search should optimize the choice of test and the choice of what to keep.
3. **Robot integration.** First remove the quadruped’s alarm. Next, test a frozen grasp policy and a frozen fill policy with a learned transition between them. Release the walking and manipulation work separately until both pass their individual tests.

## From a button to a biped

| Stage | What we build or reuse | What stays unfamiliar |
|---|---|---|
| 1. Stop the flow | Small GPU simulator with a known answer. Learn when a test helps. | New flow rates, residual flow, ambiguous cues and unexpected replacements. |
| 2. Detect a change while walking | Reuse [the quadruped policies](../quadruped/). Remove the scheduled check. Test both passive monitoring and active probes. | Unknown failure time, no-fault trials, weak motors, slips, pushes and combinations. |
| 3. Learn the arm skills | Use the installed two-arm and mug assets. Practice reaching, gripping, pressing, stopping and setting down. | Novel cup geometry and starting poses. Evaluate [RUABench Fill Cup](https://ruabench.github.io/docs/fill-cup.html) separately using its own rules. |
| 3a. Drive and grasp | [Stretch 3](STRETCH.md) can move the arm and base together. Test whether separate parking and grasping skills make an empty-cup delivery possible on the first try. | Hold out kitchen layouts and the complete trip. Track whether each parking pose leaves enough room to grasp the cup. |
| 4. Walk with a load | Start with the installed humanoid and a rigid payload. Add a moving load and a slosh approximation. | Unseen fill fractions, turns, starts, stops and obstacles. Compare with a trajectory planner. |
| 5. Join the skills | Hold out the complete sequence. Start with a supplied skill order. Then let a planner choose, retry or decline using the same library. | New layouts and new pairs of skills. Measure success at every transition and over the entire trip. |
| 6. A lifetime of kitchens | Simulate returning to the same kitchen, then visiting unfamiliar ones with related and unrelated equipment. | Hidden equipment changes, a new route, a waiting recipient and a conflicting old memory. |

Keep a walking controller active throughout. Ask it for velocity and posture while an arm policy requests end-effector motion and grip. A coordinator checks whether the next skill can start from the proposed pose. For example, a good grasp must leave enough reach to operate the dispenser. Test a joint controller against this scheme because arm motion and balance affect each other.

For the final simulation require a single uninterrupted trip from the request through navigation, cup selection, grasp, filling, transport, and transfer to a simulated recipient. Measure final delivered volume, spills, dropped objects, falls, collisions, unrequested human help and completion time. Score a tray placement separately. A script that supplies the sequence tests execution. A language model that sees the request tests planning too. Freeze the prompt and count any model calls.

## What our experiments actually support

* [Walking](../quadruped/REPORT.md) took 2.90 s including a short varied lesson versus 4.87 s from scratch on six new seed pairs. The full lesson on the original seeds cost 5.33 s versus 4.76 s. Healthy walking after short-lesson transfer was worse, 92.55% versus 99.87%. Lesson cost and retention can change the conclusion.
* [Knee diagnosis](../quadruped/) raised right-knee walking success from 2.25% to 91.02% against identical ignored commands. The check time and reflection rule were supplied. [LunarLander](../lander/reliability/) benefited from an explicit drift estimate in wind. Both motivate testing autonomous, temporary adaptation.
* [Inventory transfer](../inventory-transfer/) nearly tied scratch after charging for the lesson. [Town eleven](../childhood/eleven/) showed that a compact exception can be useful, and [the quiz](../sleep/) showed that lookup can be cheaper than integration.

The research claim worth earning is that **earlier experience lowers the cost of finding out what matters in a different environment, without increasing serious mistakes or sacrificing old abilities**. We have not yet demonstrated that.
