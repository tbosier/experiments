# Does a second maze get easier?

An agent practices Boolean questions, another maze, or both. Then the walls move. All comparisons use the same 128 map seeds.

**Knowing how to navigate helped most.** With the same goal, training on the second maze took 5,720 moves on average after the first maze, versus 11,530 from scratch. The extra effect of logic practice was unclear. A 16-byte action table could restore the old path when the original layout returned.

From the [RL folder](../#quick-start), try a saved path or rerun the full study.

```sh
python src/recall.py mazes --skill A --on A --use table
python run.py mazes
```

[Design](DESIGN.md) · [Results](REPORT.md) · [DQN](../src/learner.py) · [Experiment](../src/experiment.py) · [Ten mazes](../src/sequence.py)

For every saved neural policy, import the optional [rl-mazes.zip](https://github.com/tbosier/experiments/releases/download/rl-v1/rl-mazes.zip) and run `python src/recall.py mazes --verify`. The tables and the starting network for the next study are included here.
