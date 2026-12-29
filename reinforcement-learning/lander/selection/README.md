# Could a complete beginner learn from the same 256 examples?

**Yes.** On the [six original notebooks](../return/), a fresh network landed **94.7%** of the time after 512 updates. A pilot that used to know how to land reached **95.7%**. Both could also complete over 93% of courses in a second game. Pairing the same situations with the wrong answers took both students down to **zero** successful landings.

Think of a former cyclist who can no longer ride. Give them and a beginner identical illustrated lessons. Seeing the old cyclist riding again tells us the lessons worked. To find out what past experience contributed, watch both riders after the **same amount of practice**.

On those original six notebooks, the beginner was already ahead on landing after 64 updates, 69.7% to 13.8%. At 256 updates both averaged over 90% on landing. Both needed until the 512-update check to average over 90% on both games. A third group, beginners who had already practiced flight, reached both marks at 256 updates.

## Did experience buy time?

We trained 32 new pairs in [LunarLander-v3](../) and [Drift Relay](../../relay/). Only one pilot in each pair trained on landing first. Both then practiced the same flight game for 3,072 updates, with an independent flight teacher. Each group then landed only once in 3,200 attempts.

Each notebook had 256 synthetic situations and the expert's scores for all four actions. Students practiced matching those answers while learning flight from a second set of teacher answers. At 512 updates each note had been seen 512 times. **No new landings were attempted during this training.** All landing rates come from separate tests in the actual game.

![Landing and flight performance at five checkpoints and the effect of choosing what to remember](comparison.svg)

At 64 updates the former landers led the equally flight-practiced beginners **58.6% to 1.8%** on landings. They also slipped to **52.0%** on flight against **87.8%** for the beginners. By 512 updates both landed about 88% of the time and flew about 99% of courses. A completely fresh student, learning both games at once, landed 85.9% and completed 99.0% of courses.

**How quickly did pilots reach 90% on both games at once?** For each of these three starting points the median first observed checkpoint was 256 updates. We counted all 32 students per group, including the four or five that never reached the mark. We tested at 0, 64, 128, 256, 512 and 3,072 updates.

A fourth group kept the former pilot's hidden layers but replaced the weights and biases for its four landing actions with fresh ones. At the 128-update check, 21 of 32 cleared 90% on both games, compared with 6 of 32 intact returning pilots. This is exploratory. We added that checkpoint after seeing early results. Resetting the outputs changes both the information and the scale of the scores.

The two studies disagree on who learned landing faster at first. The fresh network beat the returning one at 64 updates on the old notebooks. The newer pilots had a shorter landing curriculum and different flight teachers. Several things changed together. The [curves and paired intervals](REPORT.md) show both studies separately.

## Which moments should a pilot remember?

Before changing games we collected 4,096 real gameplay situations per pilot. The automatic selector tries to cover the different decisions the pilot makes. It prefers situations that look different to the network, including examples of different actions. The weighted version puts extra emphasis on decisions that change under small weight perturbations. We supplied the rule, task cue, budget and sleep schedule.

| Examples stored | Bytes | Random | Coverage | Weighted coverage |
|---|---:|---:|---:|---:|
| 64, planned test | 1,536 | 89.1% | 87.7% | 88.6% |
| 16, exploratory | 384 | 63.3% | 78.9% | 78.0% |

These are successful landings for returning pilots after 512 updates. We averaged five random draws per pilot. Flight stayed near 99%.

- **At 64 examples the selector missed its target.** The weighted gain was −0.5 percentage points, with a 95% paired interval from −4.4 to +2.1. We had asked for a gain of at least five points. With the same random examples, previous landing experience did help by 2.6 points [+0.5, +5.2].
- **At 16 examples, selection helped on average.** Weighted selection added 14.7 points [+4.8, +24.1] over random. Simple coverage did at least as well on average. With the very same 16 weighted examples, former landers beat flight-only beginners 78.0% to 67.8%, a 10.2-point advantage [+1.6, +19.5]. We [added this test](FOLLOWUP.md) after seeing early screening results.
- **What did random selection miss?** In 121 of 160 random 16-example notebooks at least one side jet was never the expert's first choice. All 32 notebooks from each coverage method included both. We would need a separate test to establish whether that explains the gain.

The original teachers varied. Pilot 227 landed just once in 100 attempts before the switch. With 64 weighted examples its student also landed once, while random examples produced 50 landings on average. All 32 pilots count in every comparison, including the weakest. [See the individual scores](REPORT.md#how-well-did-the-original-pilots-land).

Open [the interactive viewer](explorer.html) from a local checkout. With 16 examples, try pilot 226 and then 229. The same selection rule helped the first and hurt the second. The viewer shows the actual states, teacher answers and test outcomes for each notebook.

## What did sleep cost?

Here sleep means updating one network offline to imitate two teachers. The stored reminder can be discarded afterward. The reminders cost 24 bytes each in FP16. The trained network has 5,125 FP32 parameters and occupies **20,500 bytes** without file headers. The temporary training process also needed a flight teacher, optimizer and generated inputs.

Keeping two callable networks took **20,396 bytes** including a tiny 412-byte flight policy. They landed 87.8% of the time and completed 99.1% of courses without any recovery updates. With only these two games and a supplied task cue, separate policies were the simpler deployment.

On the RTX 5090, the original six took about **0.068 seconds** per student for 512 updates after setup. The new experiment trained 25 variants in parallel in **0.100 seconds** per batch of 512 updates. Collecting and labeling the gameplay pool took about 0.216 seconds per pilot, plus 0.048 seconds for weighted selection. These times exclude evaluation and the original expert training. [Stage timings and PPO costs](REPORT.md#timing-on-the-rtx-5090) are separate.

From the [RL folder](../../#quick-start), with CUDA-enabled PyTorch, recreate one student using the bundled starting weights and a 384-byte notebook.

```sh
python src/selection_one.py extract runs/example --seed 201 --notes 16
nice -n 15 python src/selection_one.py rehearse runs/example --steps 512
```

[Full report](REPORT.md) · [Design](DESIGN.md) · [Original plan](PLAN.md) · [Reproduction and downloads](REPRODUCE.md) · [Scores](scores.csv) · [Paired intervals](differences.csv) · [Model inventory](checkpoints.csv)
