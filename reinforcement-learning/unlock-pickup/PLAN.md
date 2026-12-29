# Can the agent learn when to let go of the key?

Original proposal. See [results](README.md), [execution details](REPRODUCE.md) and the [additional comparisons](FOLLOWUP.md).

The [LunarLander study](../lander/selection/) showed how much a good teacher can give a beginner. Here the first test gives every agent only the game's reward on the final task. Can practice on the pieces help it discover the solution to a new problem on its own?

## Target

Use [XLand-MiniGrid](https://github.com/dunnolab/xland-minigrid), a JAX implementation that can run both the environment and PPO on the GPU. Pin [revision 0d306d1](https://github.com/dunnolab/xland-minigrid/tree/0d306d1414dcb6e451358d94e7d9a91879462ee1). Report scores as XLand-MiniGrid results. [Farama's MiniGrid task](https://minigrid.farama.org/environments/minigrid/UnlockPickupEnv/) is a related implementation.

In [MiniGrid-UnlockPickUp](https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/src/xminigrid/envs/minigrid/unlockpickup.py), the agent starts in one room with a key. A locked door separates it from an object in another room. Positions, orientation, colors and object type vary. Each episode allows 288 actions. [Opening the door leaves the key in the agent's only pocket](https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/src/xminigrid/core/actions.py). The agent must find a place to put it down before collecting the object. The [target reward](https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/src/xminigrid/environment.py) comes only on success and favors shorter solutions.

**Question.** Does practicing how to free an occupied hand help an agent chain two previously learned skills together? The new task will never tell it which skill to invoke.

## Lessons

| Lesson | Practice | What it isolates |
|---|---|---|
| Navigate | Built-in EmptyRandom, with randomized starts | Turning, moving and reaching a goal |
| Unlock | Built-in [Unlock](https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/src/xminigrid/envs/minigrid/unlock.py), ending at door opening | Obtaining and using a tool |
| Collect | Proposed single room with one target and an empty pocket | Finding and picking up an object |
| Exchange | Same single room and target, starting with a different object in hand | Making room for something more valuable |

Neither single-room drill contains doors or keys. Keep the two drills identical except for the starting inventory. Ensure the carried object differs from the target. Use the same sensor and action interface throughout. Keep the complete problem out of the lesson set.

The [stock observation](https://github.com/dunnolab/xland-minigrid/blob/0d306d1414dcb6e451358d94e7d9a91879462ee1/src/xminigrid/core/observation.py#L32-L42) hides pocket contents. At reset the two single-room drills can look identical. A student could learn to try dropping something before every pickup. Track empty-handed drop attempts, premature drops of the key, and successful drops after opening. Allow dropping the key on either side of the door. Success on its own would establish useful behavior, leaving open how the agent represents inventory.

## Comparison

Use the same small convolutional encoder, GRU and PPO actor/critic in every arm. Feed the local tile view, previous action and previous reward. Never feed global coordinates, hidden state from the simulator, a lesson selector or a progress flag. Reset the recurrent state at episode boundaries. Transfer all network weights and use fresh optimizer state when switching to the target.

| Arm | First 128 updates | Remaining 384 updates |
|---|---|---|
| Scratch | Target | Target |
| Movement | Navigate | Target |
| Key | Unlock | Target |
| Empty hand | 64 Unlock and 64 Collect | Target |
| Full hand | 64 Unlock, 32 Collect and 32 Exchange | Target |
| Joint | Mix lessons with the target across all 512 updates, matching the Full hand arm's total actions per task | Continue the same mixture |

Interleave the lessons within each preparation period. The main comparison replaces half the Collect practice with Exchange. The Joint arm can see the final problem from the beginning. Give every arm the same 4,194,304 training actions per seed, using 128 parallel environments and 64 steps per update. Six paired seeds across six arms cost 150,994,944 training actions before evaluation. Run a one-seed throughput and correctness pilot before committing to the full budget. Report compilation and warmup separately. Require a GPU for the experiment.

**Secondary test from LunarLander.** Fork the saved Full hand checkpoint at the switch. Restore just the final action layer to its initial random weights and biases. Keep the encoder, recurrent weights and critic. Both branches start with fresh optimizer state. Compare to ordinary Full hand and scratch. This adds 18,874,368 actions across six seeds, saving the cost of repeating preparation. A difference would tell us whether resetting this layer helps transfer in a second task family.

## Order of work

1. On the 5090, verify that scripted actions solve each drill and the final game. Check that opening alone earns no target reward, a full pocket blocks pickup and a valid drop frees it. Check that JAX runs the environment and PPO on the GPU. Stop on CPU fallback.
2. Run a separate pilot seed on Scratch, Empty hand and Full hand. Check that the lessons are learnable, measure throughput, and estimate the full wall time. Keep this seed out of the main results. If the target produces no successes, report the stage breakdown before revising the budget. Keep any revised protocol separate.
3. Run the six paired seeds and the action-layer reset comparison. Freeze the online results before trying any teacher examples. Report every seed, paired differences and uncertainty. Six seeds make this an initial study.
4. Test offline sleep separately. Use the same stored sequences with a returning student and a freshly initialized student. Include an unrehearsed copy of the returning student. Reconstruct recurrent state from the saved histories and count that context in the storage budget. Score the lessons and the final game again. This separates what the notes teach from what the returning agent already knew.

## Measurements

- Check every 32 updates and immediately before first exposure to the target. Measure time and actions to two consecutive checks at 80% success on 128 validation layouts. Use total cost from initialization and additional cost after preparation. Report misses at the limit and success over the entire learning curve, even if nobody reaches 80%.
- After the fixed budget, test on 512 reserved layouts per seed. Keep map identities disjoint across training, validation and test. Log first pickup of the key, first door opening, freeing the pocket after unlocking, crossing the doorway and collecting the target. These events are diagnostics only.
- Retest prior skills with the final model. Compare the Full hand endpoint before and after offline replay using stored sequences from old lessons and the new task. Keep the original weights and replay data separate. Track actual replay time and storage.
- Save every starting policy, preparation endpoint, target checkpoint and consolidated model with its seed, optimizer state for resumption, version, training actions, score history, wall time and byte counts. Keep exact evaluation inputs. Test restoration before reusing any checkpoint.

The main comparison is Full hand versus Empty hand on success across the target learning curve at equal target practice. Compare Full hand versus Scratch on the total cost to reach the threshold, including preparation. If transfer saves target actions but costs more overall, report both. Check success before any target updates to separate immediate reuse from faster learning.

The useful result could be a failure. If the agent opens most doors but cannot finish, inspect what it does while holding the key. If Exchange helps in a single room and fails to transfer, varying the room geometry and the timing of inventory changes becomes the next question.
