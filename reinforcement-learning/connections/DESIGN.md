# What can two frozen pilots learn together?

[Results](REPORT.md) · [Scores by seed](scores.csv) · [All matrix measurements](matrices.csv) · [Tests on saved weights](probes.csv) · [Pair selection](pairs.csv)

## One comparison during learning, another after learning

The [landing experiment](../lander/DESIGN.md) trained two policies on simplified physics with PPO. Steering and throttle each have two hidden layers of 32 units. The merge puts steering first and throttle second. Initially each 32 × 32 block on the diagonal of the second layer holds one specialist. The other two blocks are zero. In PyTorch the row is the receiver, so the bottom left block carries steering into throttle.

[Training](../src/connections.py) reuses the 12 archived handoffs. Each run gets 491,520 LunarLander actions after 98,304 lesson actions. The critic trains normally in every case. We change what the actor can learn.

| Actor training | Adjustable scalars | Constraint |
|---|---:|---|
| Full | 4,996 | All weights and biases can change. |
| Connections only | 2,048 | Only the two off-diagonal blocks can change. |
| Connections blocked | 2,948 | Both off-diagonal blocks remain zero. |
| Scratch control | 4,996 | The original scratch agent used the full 589,824 actions in LunarLander. |

A gradient hook masks the forbidden entries before norm clipping. The optimizer starts with fresh state and no weight decay. Every run verifies the frozen entries at the end. Masking still allocates a dense weight and Adam state. The number of adjustable scalars alone gives no guarantee of faster training. A blocked middle layer still permits mixing through inputs and the action layer. After unrestricted training, the two halves can change roles.

[Interventions](../src/connections_probe.py) start with each archived full pilot. Cut one block, cut both or approximate each block using its first 1, 4 or 8 singular directions. Fly again with no training. All landing comparisons use greedy actions on the same 100 simulator starts per seed, 1,581,000 through 1,581,099. A successful landing is the simulator's +100 terminal outcome. The average return also reflects how the pilot got there.

[Compression](../src/connections_extra.py) starts from a different training run where only the connections changed. Each rank-one block is an outer product of two 32-vectors. The two blocks together take 128 float32 values, or 512 bytes. This is an incremental storage cost after training and compression. The original combined actor needs 19,984 bytes. The test loads the factors from disk, reconstructs the blocks, evaluates the pilot and verifies exact restoration when they are removed.

## What happens to the old skills?

Each original lesson runs 512 new episodes per training seed. The inputs are masked as before. Steering can choose idle, left or right. Throttle can choose idle or main engine. On each state visited by the pilot we also ask what the initial combination would have done. The outputs at handoff preserve the specialists' action order within each lesson. Agreement can change without hurting performance, so we measure both action agreement and episode return.

[Pair selection](../src/connections_pairs.py) compares all 12 steering specialists with all 12 throttle specialists before any full-task training. First grade each specialist on the same 512 fresh starts in its own lesson and pick the highest average return in each group. Then evaluate the selected pair and every other combination on 32 common fresh simulator starts. This is one library of 24 policies. It cannot establish general prediction accuracy.

## Clocks and matrix measurements

The [clock run](../src/connections_clock.py) measures one CPU pilot at a time in rotating order. It repeats the lesson pair once per seed and charges that measured cost to each condition that uses it. The target is the second consecutive check averaging at least 200 points on 16 validation starts. Checks begin at zero and repeat every 32,768 full-task steps. All full-budget scores come from the separate training runs, including the published scratch baseline. One lesson update is 2,048 actions. One landing update is 4,096 actions. The clock stops at confirmation, separately from the fixed-budget experiments.

The original [lander study](../lander/REPORT.md) used 12 CPU workers at once. Here the sequential clock uses one training process on a Ryzen 9 5900X. A separate GPU timing study and some evaluation work overlapped on the same machine. System load and hardware affect the measured seconds. Absolute timings from the two protocols can differ.

At handoff and after every update we measure each block's Frobenius norm. Stable rank divides squared Frobenius norm by the largest squared singular value. Entropy rank is the exponential of Shannon entropy after normalizing singular values by their sum. The energy shares and counts use squared singular values. Every measure is set to zero for a zero block. Large weights alone cannot tell us whether an agent relies on them.

[Reproduce this study](README.md) · [Python setup](../README.md)
