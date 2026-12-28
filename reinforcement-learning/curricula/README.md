# Which logic lessons transfer?

Six lessons give 63 nonempty combinations. Each mix got the same number of decisions. I used half the agents to choose promising mixes and the other half to check them.

A frozen reader and a small controller worked well together when the maze actually required interpreting logical statements. Sequential practice alone left the old quizzes at 43.8% mean accuracy. Replaying a few older decisions brought that to 99.1%. Saving old skills and learning a new one faster gave different results.

From the [RL folder](../#quick-start), try the 6,208-byte skill on a four-choice question or rerun the study.

```sh
python src/skill.py curricula/composition/skill.bin implies 1 2117 2 27 1 623 2 1115 1 3152 2 3417 1 3627 2 1928
python run.py curricula
```

[Design](DESIGN.md) · [Results](REPORT.md) · [Per-seed data](subsets.csv) · [Lessons](../src/curriculum.py) · [Composition](../src/compose.py) · [Rehearsal](../src/rehearse.py)

To recheck every saved network, import the optional [rl-curricula.zip](https://github.com/tbosier/experiments/releases/download/rl-v1/rl-curricula.zip) and run `python src/verify_curriculum.py curricula`.
