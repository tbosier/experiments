# Follow-up for the fresh PPO baseline

The first two paired seeds both missed the 90% check with fresh PPO at the planned 16-update cap, although the mean final distance was improving. Before extending training, set a new ceiling of **48 updates** for a separate baseline run. Keep all original comparisons and all six seeds. Repeat the fresh runs from their original random seeds with the original validation and test targets. Record whether the first 16 updates reproduce the original scores.

Check the same 128 validation goals at arrival and every two updates. The first check with at least 116 successes selects the checkpoint. If no check qualifies, use update 48 and report the miss. Keep the original near lesson and adapted runs unchanged. Test at update 16, selection and 48 on each seed's 128 held-out goals. Account for the full rerun separately in the study's cost. This follow-up reuses the six seed pairs and cannot count as an independent replication.
