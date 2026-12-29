# What counts as learning again?

[Results](REPORT.md) · [Original curriculum](../DESIGN.md) · [Flight task](../../relay/DESIGN.md) · [Training](../../src/lander_return.py) · [Offline rehearsal](../../src/return_sleep.py)

## Starting points

We used discrete [Gymnasium LunarLander-v3](https://gymnasium.farama.org/environments/box2d/lunar_lander/), default gravity, no wind and the standard reward. Each landing policy has eight active inputs, two 64-unit tanh hidden layers and four active outputs. The six seed pairs, 41–46, are the first six available from the earlier study. We ran one pilot at a time in randomized order within each seed.

For **first learning** the network either starts from a random orthogonal initialization, inherits a steering or throttle specialist, or loads the [combined base](../skills/skills-41/combined.safetensors). The specialists learned in simplified physics through PPO. Each had 49,152 interactions over 24 updates. Steering practiced braking sideways drift and leveling out. Throttle practiced slowing the descent near touchdown. Their reward formulas already contain substantial control knowledge.

Each specialist occupies half the units in both layers. For a single lesson we insert its exact trained block and readout into an otherwise random policy, initially zeroing both cross-block matrices. With both lessons we load the original block-diagonal composition, preserving both sets of trained weights. All parameters are free to change under full-task PPO. These comparisons measure the full initialization strategy including its wiring.

For **returning to the task** we use existing pilots from a different point in their lives. Each had already finished 98,304 lesson actions and 491,520 LunarLander actions. The subsequent precision [Drift Relay](../../relay/precision/) teacher trained for 262,144 actions. Completing a relay requires intercepting 12 consecutive moving beacons. The saved policies let us start at the return to landing without repeating those training runs.

| Condition | State when landing returns |
|---|---|
| Separate pilots | The original 19,984-byte landing network and a 412-byte flight network distilled earlier. A known task label selects which to call. |
| Flight only | The landing network was extended and distilled on flight alone for 3,072 updates. Its hidden layers could change without a landing objective. |
| Rehearsed both | The same extension and training length, with a second loss for matching the original lander's responses to synthetic states. |

The two [shared pilots](../../relay/precision/sleep/) have one extra input and one extra output. A task cue of zero selects landing and two selects relay. During landing we optimize exactly the active 8 → 64 → 64 → 4 slice and restore the unused cue weights and flight output unchanged. The hidden weights are shared, so this can still change flight behavior. All arms use a fresh critic, a fresh optimizer and the same initial critic weights within a pair.

## PPO and stopping

One GPU performs policy inference, action sampling, advantage computation and all neural updates. Box2D simulates 16 environments serially in one low-priority host process. Each update collects 256 steps from each environment and processes them in six epochs with minibatches of 256. The 4,096 actions therefore produce 96 optimizer steps. PPO uses a 0.2 clip, discount 0.995, GAE lambda 0.97, entropy coefficient 0.006, training reward multiplier 0.03, Adam and gradient norm clipping at 0.5. Learning rate starts at 0.0007 and follows the [original lander schedule](../../src/lander_ppo.py). Time limits bootstrap from the final observation. Each seed shares reset and sampling streams across methods. Divergent trajectories are expected.

1. Test before training, then every 32,768 actions. Greedy play must average at least 200 on **both** 16-start validation sets at the same checkpoint. The second check runs only when the first passes. This allows zero-step transfer and differs from the earlier two-consecutive-checkpoint protocol.
2. Stop at the first pass or 491,520 new actions. Include failures at the cap and report pass counts. A failure time is a lower bound on the work a successful recovery would require. These capped means should not be interpreted as uncensored times to success.
3. Score the selected policy on 50 other starts. A landing means a positive terminal outcome, which differs from reaching the mean reward threshold. Neither the held-out results nor old-task scores control stopping.
4. Independently examine all returning pilots at exactly eight PPO updates. If a pilot already passed, continue to this point for the extra-practice test only. Replay its flight policy on 512 held-out courses with a tolerance of 0.10. The separate pilot remains frozen on flight by construction.

The recorded training seconds include simulation, action selection, rollout transfers and updates. Validation, setup, checkpoint I/O and final tests are separate. These small policies spend much of their time waiting for physics. The earlier single-lesson durations were not separately timed. The original paired lesson preparation averaged 14.77 s on CPU for these six seeds. Those measurements and the original one-off 261.64 s planner call are separate from the current GPU comparison.

## Retention and sleep

We [replay the original control drills](../../src/return_drills.py) before and after first learning. Each uses 1,024 fixed new starts on the GPU, its original shaped reward and a 64-step limit. We restrict observations and available actions to the corresponding drill. This measures how the full pilot behaves when given the simpler interface again.

The additional offline tests all operate on saved weights. No simulator data enters the replay loss. Each update has 256 synthetic flight states and 256 landing states. The [losses and state generator](../../src/relay_sleep.py) are reused from the earlier experiment. Adam starts at 0.002 and decays to approximately 0.00016 over 3,072 steps. We save the intermediate result at 512 steps too.

- **Fixed notes** starts from the flight-only network before any attempt at relearning. We prepared 256 synthetic landing states and teacher logits, rounded them to FP16, then removed the pilot from the replay inputs. Each state has eight features and four logits. The fixed examples take 6,144 bytes. The experiment simulates notes kept before the original teacher became unavailable.
- **Saved teacher** starts at the same point and can query the full original pilot on fresh synthetic states. Both methods keep the initial flight-only network as a frozen flight teacher during rehearsal. The final student has 20,500 bytes of FP32 parameters and needs neither teacher.
- **Rehearse again** starts with the joint policy after the eight extra PPO updates. Its current behavior teaches landing, while the pre-practice joint policy teaches flight. This tests whether a second sleep can recover the other skill.

Timing starts before generating the synthetic data and ends at the corresponding checkpoint. The 512-step timing includes the setup for the full sequence. GPU graph capture and the one-time optimizer warmup are separate. These byte counts measure learned values and saved examples. Optimizer moments, temporary teacher copies, activations, synthetic batches and file headers also take space during training or archival.

## Reuse

Every 32,768-action checkpoint includes the actor weights. The selected files, stage timings and evaluation results are in [scores.csv](scores.csv) and each trial's `result.json`. The [inventory](checkpoints.csv) records actual file sizes, raw tensor bytes and SHA-256 digests. Later trials can reload these actors with a fresh optimizer. The snapshots do not contain the live Box2D scene, critic or Adam moments needed for exact mid-rollout continuation.

Use the [project environment](../../#quick-start) with a CUDA wheel. From `reinforcement-learning`, repeat the study from the original saved lessons and pilots with one serial Box2D driver.

```sh
nice -n 15 python run.py revisit --device cuda
```

For an interrupted run, the stage scripts accept an existing output directory. Each training script skips completed seed and method pairs. Supply a fresh directory if changing methods or hyperparameters. For example, to repeat a single pair of starts through the landing benchmark use

```sh
nice -n 15 python src/lander_return.py runs/first-pair --arms scratch skills --seeds 41 --device cuda
```

To load the saved actor for a new experiment without playing any episodes, use Python with `PYTHONPATH=src`. The default checkpoint is the first confirmed pass or the cap. Specify an available action count or sleep step to choose another.

```python
from pathlib import Path
import torch
from lander_return import load_pilot

data = Path("lander/return")
gpu = torch.device("cuda")
base = load_pilot(data, "skills", 41, gpu, actions=0)
trained = load_pilot(data, "scratch", 41, gpu)
remembered = load_pilot(data, "replay", 41, gpu, actions=0)
restored = load_pilot(data, "notes", 41, gpu, sleep_steps=3072)
```

These calls return the active landing network. The shared safetensors files also hold the cue weights and extra flight output. [Flight evaluation](../../src/return_flight.py) loads the complete networks. To regenerate just the tables and figure from the included measurements, run `python run.py reports`.
