# Which past actions justify a change now?

**First experiment.** On the steering simulator, a push of $+1$ in lateral speed might earn $0.30\pm0.05$ extra return near a bend. If the wiring reverses, a different button now produces that push. A button whose effect could have either sign gets no endorsement. The useful memory is the return per unit of motion.

## Measure the trade

In development, replay the same seed and action prefix twice. Compare one alternative with the baseline, then resume that baseline for 15 steps. Charge both runs. Group pairs by observed state and baseline action. For each alternative per source world, store mean differences in next velocity $z_i$ and 16-step return $y_i$, adding back the difference in first-action fuel or steering costs. Start with exact road states. For each frozen PPO pilot separately, use coarse bins of height, tilt, descent rate and lateral error $x+v_x$, with $z_i$ measuring $(v_x,v_y,\omega)$.

Within a bin, intersect the constraints on plausible return slopes

$$
P=\{g:\ \|g\|_\infty\le G,\quad |z_i^\top g-y_i|\le e_i\ \forall i\}.
$$

At runtime estimate a box $D_a$ around each action's expected velocity difference from the baseline. Regress the last 64 observed velocity increments on non-coast command indicators and an intercept for drift. Include tilt-dependent thrust terms in flight. Set box widths from prediction errors on separate development worlds. Skip unsupported comparisons, contact, empty bins and inconsistent constraints.

## Decide and compress

Assume the target's expected 16-step gain before first-action cost differs from $d^\top g$ by at most $b$ for one common $g\in P$ and true effects $d\in D_a$. Use a common $e_i$ initially. Set $G,e_i,b$ from maximum absolute fitted slopes, training residuals and omitted-world residuals respectively under leave-one-world-out ridge fits on development data. These assumptions can fail on new worlds. Keep the baseline unless an alternative has a strictly positive margin, then take the largest.

$$
M_a=\min_{d\in D_a} m(d)-b-\Delta c_a,\qquad
m(d)=\min_{g\in P}d^\top g
=\max_\lambda\big[y^\top\lambda-e^\top|\lambda|-G\|d-Z\lambda\|_1\big].
$$

Here $\Delta c_a$ is extra immediate cost and $Z$ contains columns $z_i$. Expand $d=Z\lambda+r$ and apply the constraints to obtain the lower bound. Linear programming duality makes it tight. Signed weights combine old effects and charge for unsupported motion.

Cache vertices of $P$. The concave $m$ attains a minimum at a box corner. Splitting $\lambda,r$ into positive and negative parts gives a dual with $p$ equalities in $p$ physical dimensions. An optimal basic solution therefore needs at most $p$ records per corner. Keeping the winner's witnesses preserves its score while competitors can only lose. That is **at most 24 records for one flight decision**, with no bound for future queries.

## Try to break it

Compare against sign-corrected feedback, the [drift correction](../../../lander/reliability/router.py) and ridge regression on identical pairs at matched override rates. Reject the gate if it fails to reduce harmful overrides on held-out branches or hurts full-flight landings. Changed continuation behavior can invert slopes despite correct actuator estimates.

[Inverse dynamics transfer](https://arxiv.org/abs/1610.03518), [polyhedral gradient estimation](https://doi.org/10.1002/oca.3157) and [baseline fallback](https://proceedings.mlr.press/v97/laroche19a.html) have precedents. The proposed test combines them through sparse evidence for each discrete override.
