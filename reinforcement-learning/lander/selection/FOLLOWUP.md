# Why test 16 notes again?

The [fixed comparison](protocol.json) uses 64 notes from real gameplay and 512 offline updates. We kept that analysis intact.

Once the first four archived pilots had finished the full selection screen, weighted coverage on 16 gameplay examples averaged 80.75% landings and uniform selection averaged 18.25%. We decided to check this finding on the fresh pilots before looking at any fresh landing results.

- Use the first 16 entries of each fixed 64-note order. This costs 384 bytes per notebook. Use the same state–answer pairs, frozen flight targets, 512 updates and test cases as in the main comparison. Each note appears 16 times per update. Count 4,096 prior game actions for collecting the candidate pool.
- Compare five random draws per pilot with plain and weighted coverage. Also give the weighted selections at both sizes to the student with flight practice and no landing background. The size extension and this history comparison are exploratory.
- Estimate differences over pilot pairs, including losses and ties. Report the outcomes regardless of the sign. Keep the primary five-point test restricted to 64 notes. The selector computed the entire 64-entry order, so it pays for 64 even when we discard the last 48 entries.

## When did the new pilots catch up?

The original schedule had an eightfold gap between 64 and 512 updates. After seeing the six original curves and early results for the new pairs, we added 128 and 256 updates for the four student histories using 256 synthetic notes. These intermediate checks are exploratory. We kept all training and test inputs fixed.

The [replay script](../../src/selection_curve.py) used the same batch shapes, starting weights and optimizer schedule. It required exact agreement with the original weights at both 64 and 512 updates for every history. It saved the intermediate weights separately. The `archived_mid` and `confirm_mid` folders contain these snapshots and their evaluations. Their rows use the original study names in [scores.csv](scores.csv).

These checkpoints let us compare performance at the same practice budgets. A threshold crossing could occur between tests, and a policy can later fall below the threshold.
