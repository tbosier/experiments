# Ten short decision problems

A task lasts eight steps with two actions and 16 states. All 16 starting states have equal probability, as do the 16 possible shocks per step. [The simulator](../src/lifetime_world.py) supplies the current state as a scalar, four bits, two smaller integers and an indicator vector. The actor also receives time, a family label and a task label. These are designed features.

| Family | Decision | Change between versions |
|---|---|---|
| Inventory | Replenish five units or wait. Keep stock near six. | Demand shifts from 1 or 3 to 2 or 4. |
| Corridor | Move left or right with a chance of stalling. | The absorbing goal moves from state 6 to 8. |
| Dispatch | Accept a job using one limited slot or skip it. | The four fares change. |
| Stopping | Take an offer or pay to wait. | Waiting becomes more expensive. |
| Logic gates | Open a gate or deny entry. | Require all requested bits or any overlap. |

The evaluator computes exact expected return by backward induction over every state and shock. The learning loss uses sampled actions, transitions and rewards. A score of zero is uniform random play, one is the optimal policy and negative scores are possible. Stop at the first check reaching 0.90, starting at zero updates. Each method gets at most 48 updates. Evaluation provides the stopping decision. No optimal actions or returns enter training.

## What can the agent remember?

Each 39 → 32 → 32 → 1 tanh actor produces one binary-action logit. A new critic and Adam optimizer are used for each task. PPO uses 64 episodes per update, four full-batch passes, learning rate 0.005, clip 0.2, entropy coefficient 0.01, discount 1 and GAE lambda 0.95. The 512 actions in one update count even if the goal has become absorbing. All conditions use the same initial network per seed and indexed streams of starting states, shocks and action draws for a task. Repeated fresh training should yield the same cost at every position.

- **Scratch** trains each policy from the original random weights and saves it for later evaluation.
- **Fine-tuning** carries the most recent policy to the next task.
- **Family library** retrieves the policy from the other version of the current family if seen. Otherwise it starts fresh. All visited policies stay available, including ones that hit the cap.
- **Rank four** uses the same rule and stores differences relative to the initial random actor. The first two weights are truncated by SVD. Biases and the final layer use dense differences. Each update costs 2,548 bytes plus a once-only 9,476-byte base. Storage is counted after compression, and retention uses the reconstructed policies.
- **Sleep** fine-tunes yesterday’s student on today’s problem. After the first problem, each night starts from yesterday’s student. A new student gets 64 Adam steps fitting the old student’s logits on previous tasks and the new teacher’s logits on the latest one. Each step includes every possible time and state for each seen task, weighted equally, using squared logit error and binary cross-entropy. No new rewards or transitions are sampled. This is 576 additional optimizer steps over the sequence.
- **Try every policy** tests the fresh network and all available policies on eight common new episodes each. Use the highest sample return, breaking ties in favor of the first candidate. All trial actions are charged. The first task needs no trials.

The second experiment compares scratch and both family libraries against copies with one added rule. When a retrieved policy fails to qualify by four updates, reset actor, critic and optimizer to the same fresh initialization. Continue with the next unused action draws. At most 44 updates remain.

## Pairing and time

The first study uses seeds 113–124 and the follow-up uses 321–332. Each seed shuffles the ten tasks, then supplies all ten cyclic rotations. This balances task identity at every position. The rotations within a seed share weights, random streams and neighbors. Reported intervals resample the 12 seed blocks as units. These are exploratory results on the same five problem families.

Per-step elapsed times include task-specific retrieval, updates, checks, compression and replay. They exclude preparing the common task tables, random draws and the separate retention audit. The runs used eight concurrent workers on a Ryzen 9 5900X, with other experiments running on the same machine. Raw NPZ files include the acquisition record and the entire retention matrix after each task. Missing entries refer to future tasks.

[Return to results](REPORT.md)
