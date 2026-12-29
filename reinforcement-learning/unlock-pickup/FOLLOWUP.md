# Extra confirmation

The first three main seeds made rapid progress with inventory practice. One of the next three did not learn Unlock in preparation. The first six seeds stay in the original comparison regardless of how they finish. The separate pilot (1009) remains excluded. We chose the following follow-up before training any new seeds.

Run 12 independent pairs (401–412) on the same training bank with new disjoint validation and test maps. Repeat four conditions at 512 updates each.

- Full hand and Empty hand use the same schedules as the six-seed comparison.
- Scratch uses the target for all 512 updates.
- Restart also uses the target for all 512 updates. Give it the staged learning rate, fresh optimizer and episode reset at update 128. This controls for the switch itself.

Use the same architecture, hyperparameters, validation rule, endpoints and sampled policy. The primary question is whether replacing half the Collect practice by Exchange increases mean target validation success throughout the 384 updates following the switch. Use trapezoidal integration from the pre-switch check through the final check. Average paired differences over training seeds and bootstrap whole pairs 10,000 times. Report final test scores and failures at the limit separately. Keep the confirmation separate from the initial study and from offline replay.

The original six Full hand students supply the offline experiment. For each, collect 64 independent 32-step streams per task from training maps. Use the preparation model for Unlock, Collect and Exchange, and the final model for the target. Practice with the first 2, 16 or 64 streams per task, comparing a fresh student with the returning one at 64, 256 and 512 offline updates. Include the unmodified original in the table. Retain all six students even if their teachers failed.
