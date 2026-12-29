# Can we reduce LunarLander failures without training more networks?

Use six saved PPO pilots (41–46) from the [adaptation study](../adaptation/), after home, gravity, wind and both, before weak thrust. Keep every pilot.

* Evaluate home, gravity, wind, both, and an 18% loss of main thrust. The last is the main transfer comparison. Use 128 disjoint new starts per world, shared by all methods within a world. Re-test the six weak-thrust scratch actors selected previously (first competence check or cap) on weak thrust. No new PPO updates.
* Compare individual policies, their mean logits, left-right symmetrization of the first pilot and of all six, and a rule to coast once either leg registers contact. A reflection swaps jets and leg contacts and reverses horizontal motion, tilt and spin. Also report the development-best single pilot. Ensemble comparisons must include the costs of all six prior runs.
* Try a feedback controller built by hand, with a small grid of target tilt, braking and estimated wind correction settings. Use 16 separate development starts per world. Choose highest worst-world landing count, then total lands, then total return. Run this tuning separately from the PPO comparisons. It has simulator experience including weak thrust and human-supplied equations.
* Count landings, hull contacts, out-of-bounds terminations and timeouts. Measure return and the number of on-pad landings separately. Estimate paired uncertainty by resampling starts within worlds, keeping all pilots on a start together. Treat pilots as fixed at test time. These tests estimate game performance only.
## Follow-ups after the first screen

* Try 16 controller settings with earlier braking and 12 adjustments of the development-selected neural pilot. Select by total landings, worst-world landings, then return on 24 new starts per world. Evaluate on another 256.
* Compare a first coast, switching to the slow controller in apparently calm air, compensating the pilot for unexplained motion, and both changes. Choose among 18 sets of gains on 48 fresh starts in each of the two windy worlds. Test on 512 other starts per world. Count the coast step.
* Freeze those gains. Give every original pilot the untouched, coast-only and compensated tests using the same 256 new starts per world. This repeats the comparison on fresh episodes with the same saved training runs. It is exploratory.
