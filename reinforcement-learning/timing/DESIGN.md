# When does reusing a trained pilot save time?

[Measurements](REPORT.md) · [Per-seed results](scores.csv) · [Configuration](protocol.json) · [PPO and sleep timers](../src/timing.py) · [Landing evaluation](../src/timing_landings.py)

## What starts the clock?

A new problem arrives. An existing pilot already knows LunarLander. Train one flight policy at a time on the tighter version of [Drift Relay](../relay/DESIGN.md). Scratch PPO starts randomly. Transfer PPO folds the existing landing policy and the two original lesson networks into the same flight architecture using the saved planner response. The pilot has a shared history with those two specialists. All three remain available as source files.

Scratch and transfer receive matched action sampling draws, shuffles, simulator resets and validation starts for each seed. The policies make different decisions, so their trajectories diverge. The training order alternates by seed. We run the GPU at full float32 matrix precision, warm up both paths and synchronize for timing. The original study batched all groups together. This run measures one PPO policy at a time. The recorded 5090 runs overlapped with CPU simulations on a Ryzen 9 5900X. The machine was not reserved for exclusive timing.

- **Training time** covers rollout, action sampling, minibatch shuffling and optimization. The extra column with checks also includes model assembly, simulator setup and validation through the selected checkpoint. Neither counts process startup, loading the planner file, the one-time model calls or final held-out tests.
- **Confirmation** requires two successive checks averaging at least 10 of 12 beacons on 128 fixed validation routes. We check before training and every 8,192 moves. The earliest possible confirmation is four PPO updates. The other targets in the report are exploratory and use the same validation curves.
- **Full budget** continues the very same run through 262,144 moves or 128 updates, even if the pilot already qualified. Each update uses 64 lanes × 32 steps, followed by five passes through four minibatches of 512. The first qualifying policy and the final policy are cloned separately. Qualification and full-budget times are alternatives, never added together.

## How much does sleep add?

Repeat the [offline replay](../relay/REPORT.md) on two branches, once using the teacher saved at confirmation and once using the fully trained teacher. Both start from an expanded copy of the old landing policy. Neither branch feeds back into PPO. For each optimizer step, generate 256 synthetic flight observations and 256 synthetic landing observations, query the frozen teachers and train one shared student. The shared policy receives a task cue. This is supervised distillation on synthetic observations. It does not run imagined trajectories or select memories itself.

Time includes generating those observations, labeling them, calculating both losses and taking optimizer steps. It excludes constructing the student, serializing checkpoints and evaluation. The 128 and 512 checkpoints are early stops on the same 3,072-step learning-rate schedule. They share the same teacher and random stream within each branch. No extra simulator experience is used to learn during sleep. Sleep is paid after acquiring a flight policy, so only retention, size and subsequent behavior could justify its cost here.

All rows use the same 512 held-out flight routes and 100 held-out landings per seed. Flight completion requires catching all 12 beacons. A landing is a +100 terminal outcome in the actual Box2D simulator. The main scratch comparison keeps the old landing network too. A separate table charges the cost of learning both tasks from zero and evaluates the original scratch landing policy on the same starts.

## How to read the totals

Keeping the existing pilot and learning a new flight policy from scratch answers the practical question of what to do today. Starting with zero experience is a separate accounting estimate. It adds the cost of producing the exact source policy used for transfer, including training after qualification. The original source times come from the 12-worker CPU study. The 5090 times here come from the new individual runs. The cold totals combine those measurements and give no estimate of throughput when training many agents at once.

Training action counts omit validation and testing. One simplified lesson action, one Box2D action and one flight action have different computational costs. The data files retain both counts and wall time. Offline updates involve a different objective and batch size from PPO.

[Reproduction commands](README.md) · [Environment setup](../README.md)
