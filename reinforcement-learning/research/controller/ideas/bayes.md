# Did the jets reverse, or did the last command arrive late?

**First choice — track four possibilities and vote on the next button.** A pilot alternating left and right gives the same jet sequence under immediate reversal and ordinary one-tick delay, once the queue fills. A coast after a side jet separates those explanations. Several hypotheses can recommend the same next button while the diagnosis remains uncertain.

## Estimate motion before choosing a button

Use [Blom and Bar-Shalom’s interacting multiple model filter](https://doi.org/10.1109/9.1299). Supply four modes $j=(s,d)$ crossing ordinary or reversed side jets with zero or one tick of execution delay. Reset every flight with 0.97 probability on ordinary immediate controls and 0.01 each elsewhere. Start with a coast and pad earlier commands with coast. Set $T_{ii}=0.998$, splitting switch probability equally across other modes. These are trial priors.

For each airborne transition starting at tick $t$, predict the increment $y_t$ in horizontal velocity, vertical velocity and spin from the button actually sent $u_{t-d}$, mapped by $s$ to engine $a$. Fit mean increment $f_a(\theta_t)$ on constant, sine and cosine of current tilt and diagonal residual covariance $R_a$ with a positive floor on calm development flights. Track unexplained acceleration as a three-component Gaussian random walk with zero initial mean. Fit initial variance and process variance $Q$ by predictive likelihood on separate unchanged and windy development flights.

1. Compute $c_j=\sum_i w_iT_{ij}$. Mix previous acceleration estimates with weights $w_iT_{ij}/c_j$. Keep component means $b_j$ and variances $P_j$, including between-mode spread and adding $Q$.
2. Score before updating. Normalize $w'_j\propto c_j\,\mathcal N(y_t; f_a(\theta_t)+b_j,P_j+R_a)$. Then apply each diagonal Kalman update. Four probabilities and 24 moments need 112 FP32 bytes, excluding calibration and history.
3. Assuming each mode persists, query the same frozen pilot in descending probability order. For delay, [predict ahead through the outstanding command](https://arxiv.org/abs/2005.05440) using the increment model and pose rates fitted on source observations. Apply the [16/8 correction](../../../lander/reliability/router.py) with updated drift and invert the proposed side command under reversal. Stop once a button collects 95% posterior support and issue it. Otherwise use the existing corrected pilot. Stop adaptation on contact. Agreement cannot guarantee success.

## Cut the filter if simpler evidence wins

Excessive $Q$ can absorb reversals as wind. Compare the existing corrected pilot and a selector minimizing eight ticks of standardized squared prediction errors with identical corrections and delay prediction. Hold out reversal plus delay under ramping wind, restoration and two-tick delay. That last case can produce confident mistakes because every mode is wrong. Report false remaps on unchanged flights, missed changes, time from onset and first distinguishing command, and inference cost. Require a positive paired 95% lower bound on combined-change landing gains over both controls, resampling starts with all six pilots together. Reject a calm loss above one percentage point.
