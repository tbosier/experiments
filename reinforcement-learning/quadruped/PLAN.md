# Does learning to walk help after a motor failure?

This is an exploratory simulation. Seed 981 was for debugging and reward design. Hold it out of the comparison. Keep the endpoint fixed even if a policy peaks earlier.

* Train six paired seeds (51–56) on level ground with and without a diagonal foot placement bonus. Also train with the bonus on a range of inclines, friction and motor strengths. Give each source 96 updates. Evaluate all three on level ground for the speed comparison, then separately test a slippery floor, an uphill slope, a 3 kg payload and a passive front left knee.
* Give the robot 160 updates with its front left knee unpowered. Compare fresh PPO with starting from the final level or varied gait actor. Reset the critic and Adam for every run. Match the new random seeds across arms. Rotate order across seeds. Measure retention on healthy legs. One update costs 65,536 control decisions.
* Pass a five-second trial by staying upright, keeping within 0.75 m laterally, making 2.5 m of forward progress and lifting and planting at least three feet twice each. Randomize starts and a shove at 1.8 s. Check 256 validation starts every 16 updates, including zero. Report the first check with at least 90% passes. Charge misses the full budget and report how many missed. Test that checkpoint (or the final one on a miss) and the fixed endpoint separately on fresh starts. Use the training seed as the replication unit.
* Count synchronized training seconds and validation seconds separately. Include the full cost of prior training when comparing the total bill. Save actors, learning curves and individual test outcomes.
* Test whether a left-knee specialist can handle a passive right front knee with a known left-right reflection. Compare unchanged and reflected weights. The reflection is supplied by us and does not demonstrate learned fault diagnosis. Evaluate any diagnosis scheme separately.
## Exploratory follow-up on diagnosis

After seeing the first paired reflection results, try one 20 ms flex command to both front knees. The actor gets a scheduled check at step zero or at step 60 (1.2 s), when a fault might occur. It sees the two changes in knee angular velocity. Reflect when the right response is below 3 rad/s and trails the left response by more than 2 rad/s. This is a supplied two-way decision rule. It has no trigger for unscheduled faults.

Use the final varied-practice left-knee actor on 512 starts per seed and condition, with healthy, passive left and passive right front knees. Compare unchanged, probe alone, probe plus decision, probe plus correct side, and correct side without probing. All use the same 250-action budget. Record every outcome even if the diagnosis fails. Save sample poses from the first start of seed 51.
## Shorter lesson on independent seeds

All varied walkers passed the level check after 32 updates in the first six runs. Run a follow-up on six unused training seeds (61–66) and their own validation and test starts. Stop the same varied lesson at 32 updates, including all six seeds regardless of the level check. Compare the same knee adaptation with fresh scratch runs on those seeds. Keep the 160-update cap, 16-update checks and all previous endpoints. Include all 32 prior updates in total training cost.
## Two pulses in motion

On the first moving tests, a single flex command missed many right-side failures. On fresh starts, repeat the same scheduled failure at step 60. Give the same flex command followed by an extension command of equal size. Compare the change from flex velocity to extension velocity. Reflect when the right change is less than 5 rad/s and trails the left by more than 2 rad/s. Include the original single pulse, identical double pulses without diagnosis, and the known-side control. Keep the 250-action budget.
