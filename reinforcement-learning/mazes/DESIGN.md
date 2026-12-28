# Learning a second maze

[Follow-up study of 63 logic curricula, continual learning and skill reuse](../curricula/DESIGN.md)

[Sleep experiment with offline learning, selective recall and two runnable agents](../sleep/DESIGN.md)

[Compile learned rules with Martin and test them on the saved agents](../compiler/DESIGN.md)

[LunarLander with two pretrained specialists and a matched scratch PPO benchmark](../lander/DESIGN.md)

I tested whether an agent learns a shuffled maze faster after reinforcement learning on Boolean statements, on another maze, or on both. The runs used 128 paired seeds on an RTX 5090. Each pair shares initial parameters, layouts, exploration draws and replay sampling indices across conditions. The networks have separate weights and gradients.

**The strongest transfer came from navigation practice.** After training on maze A, learning B took about half as many moves when the goal stayed put. Moving the goal reduced the gain to about one fifth. Logic practice was hard to distinguish from other pretraining of the same length.

[Full estimates and uncertainty](REPORT.md) · [Per-seed measurements](thresholds.csv) · [Configuration and timings](run.json)

![Measured learning curves and retention](learning.png)

## Reading the results

For each condition we counted training moves until the greedy policy solved at least 57 out of 63 possible starts at three consecutive checks. We checked every 320 moves. This measures reaching the goal, regardless of path length. A policy that missed the threshold counts as 28,800 moves in these capped means.

| Ordinary maze | Fresh on the target | Starting from A | Mean moves saved, paired 95% interval |
|---|---:|---:|---:|
| B with new walls | 11,530 | 5,720 | 5,810 [5,155, 6,500] |
| B with the same new walls and a new goal | 10,985 | 8,540 | 2,445 [1,787, 3,123] |

These comparisons isolate maze practice without prior logic training. A received the full 28,800 moves before the transfer. For the proposed **logic → A → B** chain, A first qualified after 10,860 moves on average and B after 5,650. Skipping logic and keeping A increased the B average by just 70 moves, with a paired interval from −295 to +433 for moves saved by logic. The B run measured 0.55 seconds to the check for the chain and 1.12 seconds for fresh training, averaged over seeds within one parallel GPU batch. The times depend on batch size and hardware.

In a second test I changed both walls and goal nine times and carried forward the earliest qualifying checkpoint. Counting maze moves across all ten tasks gave the following means.

| Starting strategy | Maze moves | Earlier decisions | Combined decisions |
|---|---:|---:|---:|
| Reset on every task | 111,077.5 | 0 | 111,077.5 |
| Keep the last maze network | 95,052.5 | 0 | 95,052.5 |
| Practice Boolean logic, then keep the network | 92,702.5 | 19,200 | 111,902.5 |
| Practice identifying symbols, then keep the network | 93,685.0 | 19,200 | 112,885.0 |

The 982.5-move difference between logic and symbol practice had a paired 95% interval from −630 to +2,593. Maze 10 took about as many moves as maze 2. A one-step quiz choice and a navigation move can have different real costs. The decision totals weight them equally.

## What counts as logic here

Each one-step reinforcement learning trial offers four options. An option carries a symbol and a statement such as “P implies NOT Q” with the values of P and Q supplied. Either side can be negated and the operator is AND, OR, XOR or implication. Exactly one choice is true. Independently, exactly one symbol belongs to a fixed rewarded set. The agent gets 1 or 0 for its chosen option. The two pretraining conditions see identical menus and differ in what earns the reward. They use 50% random exploration.

There are only 64 input combinations. New menus of familiar combinations gave 100% accuracy. In a separate four-fold test, each run omitted a whole pair of negation flags across every operator and truth assignment. Four-choice accuracy fell to **36.3%** on withheld entries, with chance at 25%. This is weak generalization and leaves memorization as a plausible explanation for the perfect full-table result.

Plain mazes supply an open bit. Their position and action features occupy different input channels from quiz features, so only the shared hidden layers, biases and output can directly carry the effects of practice. The gated version replaces the bit by a statement whose truth indicates whether that direction is open. The statement stays fixed for that direction during training. A separate test changes all the statement draws while leaving the physical map unchanged.

A logic-pretrained network fine-tuned on the gated mazes still scored 95.8% on its quiz after B, yet solved just 3.8% of starts after B's statements were redrawn. A separate frozen reader plus a fresh navigator solved 100%. I explicitly gave that reader a job. For each formula I averaged its predicted reward over all 64 nuisance symbols, thresholded at 0.5, and fed the resulting bit to the navigator. All extracted bits were correct on the full vocabulary, so the reader gave exactly the same observations as the plain task. This isolates the value of a stable interface. The agent did not discover the split or learn which skill to call.

## The stored memories

| Memory per policy | Size before metadata | Suitable use |
|---|---:|---|
| Neural Q function | 10,433 float32 parameters, 41,732 bytes | Score a changed layout or initialize another training run |
| Action table | 64 cells × 2 bits, 16 bytes | Recall a fixed layout, goal and action order |
| Boolean reader | 64 truth predictions, 8 bytes | Interpret known statement codes for any layout |

The table uses row-major cell IDs and stores north, east, south or west. It needs a separate map identifier and a known current cell. In these tests the caller supplies the task and seed. There is no learned memory router. On new walls before training, A's table solved 9.6% of B starts and its network solved 23.1%. On return to A after B, the current network solved 40.1% of A starts. Restoring A's table or A's weights restored its original 99.2%. Those percentages use the ordinary maze without pretraining.

The paired archive stores every neural checkpoint for the two trained pretraining arms, A and the A-to-B branch, plus packed actions for A and B. The ten-maze extension stores all 5,120 tables and full neural examples for the first seed at each stage. The archive names reflect training order. See [recall.py](../src/recall.py) for decoding and verification.

## Experiment details

- Each 8 × 8 map is a random spanning tree with 12 extra passages. Every cell is accessible. Episodes start uniformly off-goal and reset on success or at 64 moves. Time limits truncate the rollout and retain the bootstrap value.
- A small Q network scores each candidate move from the cell ID, direction, normalized goal displacement and local passability signal. It has two 64-unit ReLU layers. The implementation batches independent models using PyTorch matrix operations. Full-table inference is cheap here. The loss uses only replayed transitions. Shortest paths are used for diagnostics and choosing a replay start.
- The DQN reward is +1 at the goal, −0.2 for a blocked move and −0.01 for other moves. Each update collects 32 moves and samples 128 transitions with replacement from at most 2,048 recent moves. The target refreshes every 10 updates. Discount is 0.94. Adam uses 0.003. Exploration falls linearly from 100% to 10% over 400 updates. Optimizer, target and replay state reset for each task.
- The paired experiment uses seeds 0–127, separate from a development pilot at 10,000–10,015. Each new goal differs from the previous goal. The ten-maze GPU batch continues to the cap for efficiency, but only the first qualifying weights, or the last on a miss, transfer to the next task. Evaluation and discarded training moves are excluded from interaction counts. Wall-clock timings include them.
- [data.npz](data.npz) contains per-check solve rates indexed by case, seed and check, plus the maps, quiz scores, retention probes and timing vectors. [sequence.npz](sequence/sequence.npz) contains per-stage results indexed by stage, condition and seed. [holdout.npz](holdout.npz) records the four Boolean folds. The report resamples seed blocks to preserve the pairing.
- This is a small controlled experiment with engineered inputs and known action meanings. A stronger next test would train on variable-length logical expressions and test novel compositions before asking whether the resulting skill transfers to navigation with prerequisites.

[Back to the question and run commands](README.md) · [Environment setup](../README.md)
