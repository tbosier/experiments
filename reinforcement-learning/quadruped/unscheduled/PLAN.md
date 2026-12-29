# Unannounced changes while walking

Freeze the six varied-ground actors after 160 left-knee updates (seeds 51–56) and the existing reflection transform. Use the original five-second arena, pass/fall checks and ordinary kick. There is no interruption or scheduled test.

## Development

Fit a shared neural detector on 192 matched sets of healthy and left/right complete failures per actor, stream 1301000 + actor seed. A label is available only during supervised development. Use pre-fall observations only, counting the first 16 commands after a failure. Sample 50% healthy, 25% per failed side. Inputs are the first 37 actor observations, the 12 commands and the change in those 37 observations after the command. Omit phase, elapsed time, simulation torque and failure status.

Tune the decision threshold on 192 other matched sets per actor, stream 1302000 + seed. Maximize correct diagnosis within 200 ms, with healthy and early alarm rates each at most 1% if feasible. Break ties by smaller healthy then early rates, shorter streak and higher cutoff. The saved detector selected three consecutive same-side predictions at probability at least 0.75. Compare a one-vote sensitivity check at the same cutoff after seeing the development trade-off. No training or tuning on weak motors or the extra shove.

## Test

Use stream 1303000 + seed on 512 fresh starts for each of the six actors. Within each set, share the initial state, kick and hidden event time across arms and conditions. Event time is uniform over action indices 20–165 inclusive. Conditions are healthy, failed left or right front motor, either motor at 25% strength, or intact with a separate random lateral velocity change of ±0.65 m/s at the event. The simulator changes the actuator or velocity after the command is chosen. Only the oracle can anticipate this change.

Compare unchanged walking, an immediate oracle with the correct side, and four responses at each trigger speed. Passive switches control frame using the detector. Probe sends the existing flex and extension commands, then infers the side from the velocity change. Ignore performs those same commands but stays in the original frame. Retain performs the commands but trusts the passive diagnosis. One trigger per episode, irreversible. No arm receives extra steps.

Main outcome is walking success with complete right failure at the calibrated threshold. Also show falls, forward travel, false alarms and diagnosis latency. A correct diagnosis must come before falling, on the proper side and strictly after the hidden onset (the oracle can act at onset). Report latency only for correct cases alongside their coverage. Treat healthy and shove trials as negative controls. Count all starts. For paired differences resample the six actor means together over all 46,656 ordered bootstrap draws. These intervals condition on the shared detector.
