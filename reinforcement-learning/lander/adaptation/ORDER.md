# Does the kind of extra practice matter?

An exploratory control, added after seeing strong early transfer to the weaker main engine. Compare the ordinary home pilot with five policies that each received 24 further real PPO updates. Keep the original sequence, the version with sleep and the mixed course. Add two controls.

1. Repeat normal home conditions for three stages of eight updates each. Use disjoint training episodes at each stage.
2. Visit the same three worlds in reverse order, ending with gravity alone. Use the same world-specific streams and seeds as the original sequence.

Keep the fresh critic and optimizer at each stage. Evaluate all six policies on the same **new** 32 starts for each of two conditions. The first repeats the weak main-engine test with fresh starts. The second changes a different control, reducing both side jets to 75% of nominal impulse at home gravity with no wind. Keep the main jet at normal power for this test. Apply no new training and no probe actions.

Use the change between the original sequence and extra home practice as the primary contrast here. Training seeds are still the same six. This checks generalization to different flights and a different intervention. It does not constitute an independent replication over new training seeds.
