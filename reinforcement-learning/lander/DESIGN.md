# Two small policies before the first landing

[Measured results](REPORT.md) · [Learning curves](comparison.png) · [Per-seed CSV](curves.csv) · [Astra’s curriculum](curriculum.json)

**The two specialists saved 44.4% of training actions on average, including the lessons.** Before any full-task updates, their combined policy averaged 231.4 points on 100 new starts per seed. Eight of twelve combinations cleared 200 points on that check. By the end of an equal training budget, the scores were close. This course helped most at the beginning.

![LunarLander learning curves at matched full-task and total training costs](comparison.png)

The question is how long it takes [PPO](https://arxiv.org/abs/1707.06347) to learn the discrete [Gymnasium LunarLander-v3 task](https://gymnasium.farama.org/environments/box2d/lunar_lander/) from a random start and after a curriculum. Both arms use the actual Box2D environment for the full task, its standard reward and the same trainable network shape. The full simulator runs on the CPU. I used 12 parallel training processes on the Ryzen 9 5900X with one Torch thread each. This is separate from the Boolean compiler experiment on the 5090.

## Who supplied what?

I chose to split the controls between steering and the main engine. I supplied approximate forces, a fixed simulator for each lesson, a feature list, a small arithmetic language for rewards and the method for merging the two policies. I checked the sign and magnitude of the forces with 120 one-step environment probes across 30 initial states. These were design measurements, excluded from the training budgets. The [prompt](prompt.txt) records the assumptions.

GPT-6.3 Astra with max reasoning proposed the two objectives, observations, reset ranges, reward formulas and relative strengths at handoff. The [lesson interpreter](../src/lander_drills.py) accepts only arithmetic, a few elementwise functions and named physical quantities. No demonstration actions, trajectories from an expert or full-task learning results were supplied. The first proposal was used as written.

- **Steering** learns to brake sideways motion and settle upright. Its actions are idle, left and right. Angle and angular rate control how it drifts. Descent speed is fixed within each episode. The reward penalizes deviations from a desired projected tilt that depends on horizontal velocity, offset from center and height.
- **Throttle** learns to slow down near touchdown. The two actions are idle and main engine. The vertical simulator uses gravity and main thrust. The goal is a downward speed that decreases with altitude, with penalties for firing after contact and a bonus for a soft touchdown.

The lessons already contain substantial knowledge about physics and feedback control. This measures the value of those priors combined with PPO. It does not isolate an LLM advantage over a human-designed course or establish that an agent can infer causality from scratch.

## How two policies become one

Each specialist gets its own actor, critic and Adam optimizer. It receives 24 batches of 32 simulated worlds × 64 steps, for 49,152 actions. A lesson terminates at touchdown or 64 steps. Each uses two 32-unit tanh layers. Unused observation weights are zeroed before export.

The [merge](../src/lander_drills.py) stacks the first-layer weights and places the two hidden-to-hidden matrices on the diagonal of a 64 × 64 matrix. The output layer subtracts each specialist's idle logit from its engine logits. Steering contributes its two logit differences multiplied by 0.50, throttle contributes its difference multiplied by 0.65, and idle has logit zero. This preserves the relative preferences up to those scales. There is no external controller at inference. The next PPO step can change every weight, including the initially zero connections between the two halves.

The scratch actor uses the same final 8 → 64 → 64 → 4 architecture with random orthogonal initialization. Both full-task critics start at the same random weights within a seed. Both arms use new optimizers for the full task. Each pair has the same streams of action sampling draws and reset seeds by environment and episode number. State trajectories and reset times naturally diverge.

## Measurement

- Each of 12 seeds per arm gets 589,824 training actions. A simplified step counts as one action. Scratch gets all its steps in LunarLander. The specialist arm uses 98,304 actions in the lessons, then 491,520 in LunarLander. All runs continue after qualification.
- [Full-task PPO](../src/lander_ppo.py) uses 16 environments × 256 steps, six epochs, minibatches of 256, clipping at 0.2, a discount of 0.995 and GAE lambda of 0.97. Learning rate starts at 0.0007 and decreases on the same full-task step schedule. Training rewards are scaled by 0.03. Evaluation uses unscaled rewards. Timeouts bootstrap from the final observation. Lesson PPO uses a discount of 0.985 and GAE lambda of 0.95 with eight epochs and minibatches of 128. Counting steps does not equalize gradient work.
- Every 32,768 full-task steps, including a check at zero, the deterministic actor plays 16 fixed evaluation starts. The milestone is the second consecutive check with mean return at least 200. This is a project benchmark, so the earliest possible confirmation is 32,768 full-task steps. Repeated checkpoints can fluctuate. A positive landing means receiving the simulator's +100 terminal outcome. A high average reward and a high landing fraction measure different things.
- [Verification](../src/lander_verify.py) reconstructs every combined policy from its saved parts, checks the saved parameters exactly, reproduces its initial evaluation and replays the first 16 final test episodes of each arm. It then evaluates the combination on an extra 100 starts before full-task training. Those starts differ from the 100 final test starts and the 16 learning-curve starts. No evaluation experience contributes to training.
- Wall times include both specialist trainings for the curriculum and exclude the one-off model call, evaluation and simulator setup. They are machine-specific. For a single run from a blank slate, the 262-second proposal call costs more time than these short training runs save. The same saved course can be reused.

[Back to the question and run commands](README.md) · [Environment setup](../README.md)
