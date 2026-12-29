# Exploratory follow-up on immediate competence

The first two pilots struggled with simultaneous gravity and gusts. Before trying another method, reserve a new set of 32 real starts per world, distinct from both the original tests and calibration. Use all six ordinary home policies with no practice on the target worlds. Test whether a cheap approximation of varied flights can improve transfer.

Compare the unchanged home pilot with two versions that tune the same small affine input transformation through simulated returns. One practices in a simplified model with home physics. One sees variable gravity, gusts and turbulence. Both see nominal main-engine power throughout. Use the cross-entropy method with the same sample budget and randomness. Fold the resulting transformation into the first layer, leaving exactly the same model size. Also score varied practice combined with the predeclared estimate of braking ability.

Use 16 rounds with 64 candidate transformations, 32 corresponding flight scenarios per candidate and at most 240 simulated steps per flight. Select the mean of the search distribution at the final round without real-world tuning. Report warm time, candidate count and simulated actions separately. No full Box2D calls are allowed during this optimization. The approximate model uses the known state layout and approximate physics. It omits terrain and most contact dynamics.

Compare success on gravity plus wind and weak thrust first, then on the other three worlds. The reward, parameter ranges and training distribution are supplied knowledge. This is a follow-up motivated by the first results, with a much larger synthetic action budget than the PPO comparison. Report it separately regardless of the outcome.
