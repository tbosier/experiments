# What should an agent carry into its next task?

[Measured results and uncertainty](REPORT.md) · [All 63 mixes and controls by agent](subsets.csv) · [Learning curves](comparison.png) · [Portable skill](composition/skill.bin)

[Follow-up experiment on turning saved memories into neural responses](../sleep/DESIGN.md)

**Keep the navigator, practice new skills on a copy, and give the two a way to work together.** In these runs, that helped most when the new task actually required logical decisions. When revisiting an ordinary maze, direct navigation experience mattered more. The table at the end of this guide is a working example of a learned skill that survives later training.

## Where the agent starts

The original experiment saved 128 separate agents after a Boolean quiz and two ordinary mazes. Each agent in this study inherits its own [Maze B weights](../mazes/skills/B/plain_logic.safetensors). Each comparison branches from the same starting point within an agent. I added 48 input channels for new observations and kept every existing parameter. Setting the new features to zero preserves the earlier function. The scratch navigator provides a reference for the value of the existing weights. A small combination controller is initialized once and then trained across four different lessons.

The steps form several experiments that share checkpoints. The same agent can be copied before trying different lessons. That allows a fair comparison of what the agent would have learned from the same experience budget. The probe for two-rule adaptation, the new plain maze, the four locked layouts, and the four combination tasks start independently from the indicated saved weights. Within a sequence the agent keeps learning.

- **Maze DQN** uses epsilon-greedy deep Q-learning with a replay buffer and a target network. The output estimates discounted return for a candidate move. The target is the observed reward plus 0.94 times the best target-network score at the next state. At the goal the target is just the reward. New layouts keep the previous network and reset Adam, the target copy and the map-specific replay buffer. Old indices would refer to different walls in the new simulator.
- **Quiz Q-learning** is a contextual bandit with four choices. The only feedback is 1 or 0 for the selected option. There is no next-state value. Adam minimizes squared prediction error with 50% random exploration. Within a lesson sequence the optimizer continues as well as the network.
- **Tabular Q-learning** in the last comparison estimates immediate reward from counts of visits and successes. The task cue and two predicted bits choose which entry to update. Unvisited entries start at 0.5.

## The six lessons

Each clause has a type tag and a 12-bit observation. For the first five, low and high halves describe two unsigned six-bit words, A and B. A set bit represents an item. Treat both words as sets for the first four tasks.

| ID | Label | A true statement means |
|---:|---|---|
| 0 | All required | A contains every member of B |
| 1 | Any match | A and B share at least one member |
| 2 | No overlap | A and B share no members |
| 3 | Exactly one | A and B share exactly one member |
| 4 | Numeric order | A is at least as large as B |
| 5 | Reachability | A path leads from source to destination in a directed graph with 12 possible edges |

The graph has three intermediate nodes. The exact edge ordering is in [rules.py](../src/rules.py). A random symbol task controls for practice on a different reward rule. Another group spends its budget directly on conjunctions. Each practicing agent gets 2,400 updates of 32 choices. In a mix we sample uniformly from the included families. The number of lessons changes while total decisions stay fixed.

A single partition splits all 4,096 patterns into 2,048 for practice, 1,024 for adaptation, 512 for development tests, and 512 for confirmation tests. This split applies across tags. The first 64 agents choose the strongest single and the candidate at each mixture size. The remaining 64 test those choices on different questions. Results are specific to this vocabulary, encoding and one partition. The mixture comparisons reward coverage of these same six families. They do not establish that logic practice improves arbitrary new tasks.

## Three different reuse tests

1. **Direct transfer** asks the same network to score two clauses presented simultaneously, with one option satisfying both, one satisfying neither and two satisfying exactly one. A separate diagnostic calls the same network once per clause and adds the scores. The addition rule is supplied. It reaches 98.5% accuracy on the confirmation agents before adaptation.
2. **Learned combination** presents four successive relationships in counterbalanced order. The relationships are conjunction, inclusive disjunction, exclusive disjunction and material implication. Each has a distinct one-hot cue. Training uses nine unordered pairs of rule types and evaluation reserves the remaining six. These are separate from the first diagnostic. The direct model gets both statements and the cue. The 401-parameter controller and the table receive the cue and two binary predictions from a frozen network. Both learn their own combination rules via reward. Each task runs for 4,096 decisions. Learning curves compare identical checkpoints within tasks. The experimenter supplies the decomposition and the cue. Detecting which rules matter in an unstructured observation remains open.
3. **Physical navigation** uses an 8 × 8 map with two rooms, a key, a bridge and a goal. A cell and a key flag give 128 states. The key must be picked up before the bridge can be crossed. Two statements describe whether a move is possible. The environment samples both true for possible moves and one of the three remaining truth patterns for blocked moves. In the modular condition a frozen reader thresholds each score at 0.5 and a supplied AND gives the old navigator its familiar passage bit. It receives no ground-truth bit except in the explicit oracle control. Roughly half of training starts have the key to practice the second leg. All evaluations start without the key on each of 31 left-room cells. Reward is +1 at the goal, −0.2 against a wall, −0.01 otherwise and +0.25 on picking up the key. A redraw changes statements while keeping every transition fixed. Reported scores are the shares of starts reaching the goal.

The six separate specialists either train for 400 updates each, matching the overall practice budget, or for 2,400 each at six times the cost. Every layout receives its full training budget before the next. The time-to-criterion statistic uses the third consecutive check above 90% or the cap. Summing these times estimates sample efficiency. The implementation continues to the cap to measure fixed-budget performance and retention.

## Avoiding forgetting

On completing six sequential blocks, the agent averaged 43.8% on all six quizzes. Replaying 16 older choices per update after block one raised this to 99.1%. The examples contain only the chosen observation and reward. Rehearsing four old Maze B actions at a time uses the stored 16-byte action table and the old map observations. A margin loss favors the saved action by 0.1. The reference network is unchanged throughout.

With interleaved training and maze rehearsal the agent scored 99.2% on the quizzes and retained 99.95% of the starts on B. Yet learning a new plain layout took 14,090 moves compared with 9,465 for the previously trained navigator. Preserving a solution and accelerating the next task are different goals.

## Run the saved skill

From the reinforcement-learning folder, this command replays a held-out implication question for seed 64. It needs only NumPy and the exported binary.

```bash
python src/skill.py curricula/composition/skill.bin implies \
  1 2117 2 27   1 623 2 1115   1 3152 2 3417   1 3627 2 1928
```

Each group of four integers is a first rule ID, its code, a second rule ID and its code. The example chooses option 1. Use `both`, `either`, `exclusive` or `implies`. Code A + 64 × B encodes the first five rule families. The skill can make mistakes. This file exports the final learned estimates after all 4,096 decisions per task. The report also shows earlier checkpoints, including the first 64 decisions.

| Stored component | Bytes | Contents |
|---|---:|---|
| Reader | 6,144 | One prediction per slot, rule and input, packed low bit first |
| Controller | 64 | Four contexts × four pairs of predictions × two unsigned 16-bit counts |
| Complete file | 6,208 | The reader followed by the controller |

The binary enumerates predictions of a trained network on the finite input space. It uses no withheld truth labels. An expanding vocabulary would eventually make enumeration expensive. The complete curriculum checkpoints are available in the [optional release](https://github.com/tbosier/experiments/releases/tag/rl-v1).

[Back to the question and run commands](README.md) · [Environment setup](../README.md)
