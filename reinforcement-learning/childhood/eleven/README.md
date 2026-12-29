# What happens in town eleven?

One neural network learned [ten towns together](../mixed/). Then we took away those training environments. Could it learn a new town quickly and still play all eleven?

**Yes, when the rules carried over.** The 30 KB model took 21 ms to learn the new town, compared with 148 ms for a fresh model. **One reversed rule changed the answer.** Ordinary fine-tuning failed in every trial. Giving the agent a small place to learn exceptions worked, and a longer offline rehearsal let it put those exceptions into the original network.

[Both sizes and all results](REPORT.md) · [Per-trial measurements](scores.csv) · [Checkpoint inventory](checkpoints.csv) · [Reuse a model](#reuse-a-model) · [Training code](../../src/eleven.py)

## A new place with familiar rules

Town eleven combines all five challenges for the first time, a three-move walk and two new ferry signs. Each tide has its own hidden boat choice. A successful trip requires all ten actions to produce the required outcomes. Earlier towns combined three of the five challenges. We tested 24 seeds on an RTX 5090.

| What the small agent did | New training actions | Training time | Town 11 | Original ten |
|---|---:|---:|---:|---:|
| Start from random weights | 16,800 | 148.24 ms | 98.23% | 47.24% |
| Continue from the ten-town network | 2,200 | 20.98 ms | 98.55% | 98.99% |
| Continue, then rehearse for 16 steps | 2,200 | 39.13 ms | 98.80% | 99.37% |

The original model cost 19,200 actions and 282.56 ms to train. Loading and verifying it averaged 0.51 ms. The **7.07× speedup** compares additional training once that model exists. Paying for all ten towns just to learn the eleventh would cost more. The 302 KB network also benefited, with a 4.78× speedup. See [the timing intervals](REPORT.md).

## A familiar sign with the opposite meaning

We added a visible marker to the permit question. Whenever that marker appeared the required answer flipped. The available inputs distinguish the new rule from the old one. The agent still has to discover its meaning from rewards.

| What the small agent did | Town 11 | Original ten | Passed all 11 | Training time |
|---|---:|---:|---:|---:|
| Start from random weights | 96.70% | 18.26% | 0/24 | 138.56 ms |
| Continue, up to 32 updates | 50.35% | 65.49% | 0/24 | 276.31 ms |
| Continue, then rehearse for 16 steps | 50.11% | 96.36% | 0/24 | 295.06 ms |
| Freeze the network and learn a 40-byte table | 96.91% | 98.46% | 24/24 | 6.05 ms |
| Absorb the table in 16 offline steps | 30.20% | 90.77% | 0/24 | 28.78 ms |
| Absorb it in 64 steps | 89.81% | 65.67% | 1/24 | 71.53 ms |
| Absorb it in 128 steps | 95.67% | 92.75% | 20/24 | 150.28 ms |
| Absorb it in 256 steps | 96.85% | 98.45% | 24/24 | 278.98 ms |

Each absorption run starts from the same saved network and table. The times include acquiring the table. At 64 offline steps, 22 of 24 agents passed town eleven. Only one passed all eleven. An update can look good on the new task while damaging earlier skills.

**Keeping the table was the cheapest solution here.** Absorbing it saved 40 bytes and removed a lookup at a cost of roughly 273 ms. Of the lengths tested, 256 was the first that preserved an 80% pass in all eleven towns for all 24 small models. The experiment does not establish a minimum sleep duration.

## What the agent was given

- **Training** used the [same PPO implementation](../../src/child_agent.py) and two hidden layers of 64 or 249 units. Every PPO update uses 96 trips, 960 actions and three optimizer steps. We stop at the first validation check reaching 80% on the new town, with at least one update and at most 32. Some ferry rules can be guessed. The CSV includes scores before practice.
- **Testing** used 512 fresh trips per town with start and goal pairs held out from training and validation. We only queried old towns for scoring after each training stage. The old score averages all ten towns. Passing all eleven requires at least 80% in each town at the same checkpoint. The scratch actor never practiced the old towns. Two separate actors plus a selector would cost twice the weight storage.
- **The table** is an exploratory follow-up after seeing fine-tuning fail. We explicitly routed the two unseen ferry symbols and eight marked permit prompts to [ten trainable binary decisions](../../src/eleven_local.py). PPO learned one FP32 number per prompt from rewards. This took one update per run. The router knows which cues are new, and the test reuses the same finite cue set. General novelty detection and transfer to unseen signs remain open.
- **Sleep** is [offline distillation](../../src/eleven_sleep.py). Half the training weight comes from stored action probabilities at previously visited observations in the ten towns. The other half comes from the new teacher. After ordinary fine-tuning that teacher supplies probabilities at all visited observations. For the table it supplies greedy actions at visited new cues. The latter student starts from the old network. There are no new trips during rehearsal. The final six weight and bias tensors work alone.
- **Interpretation** is limited to these short, signposted games. The two variants, sizes and methods reuse seeds 1201–1224. The subsequent table and sleep comparisons are exploratory on those seeds. Success here says little about unstructured environments or scaling to large models.

## What was saved?

| Stage | Contents of each safetensors file |
|---|---|
| [bases](bases/index.json) | Joint ten-town policy and its 7,856-byte replay table. Both model sizes are included. |
| [wake](wake/index.json) | Scratch and fine-tuned weights from the stopping point, plus the new teacher. |
| [tune16](tune16/index.json) | One consolidated policy after ordinary fine-tuning and sleep. |
| [local](local/index.json) | Ten learned cue parameters and their replay targets. Reuse with the matching frozen base. |
| [cue16](cue16/index.json), [cue64](cue64/index.json), [cue128](cue128/index.json), [cue256](cue256/index.json) | Independent consolidation checkpoints with the lookup removed. |

Each stage index records seeds, parent file hashes, exact file sizes, device, software versions, timing and held-out scores. PPO curves contain cumulative training seconds, cumulative validation seconds and validation success after each update. The replay tables use 7,856 bytes before the move and 8,016 bytes afterward. Deployment sizes count only FP32 learned values. The files contain additional data for reuse. These are stage boundaries with fresh optimizers, so a restart does not resume an in-flight Adam update.

The earlier study archived evaluation scores for joint training. We rebuilt the 48 bases once using the same recipe and seeds. Forty matched every old town score exactly. The other eight differed on retraining. Every new comparison uses its own saved starting policy and the same test trips for before and after. All saved models passed reload checks on the original GPU.

CPU and CUDA can generate different trips from the same seed. We [saved the exact test inputs](exams/index.json) from the original device for all 24 seeds. The scorer loads these trips independently of the training and validation samplers. Replaying all 864 policy evaluations on the archived trips reproduced the original GPU scores.

## Reuse a model

From the [reinforcement-learning directory](../../#quick-start), use a CUDA-enabled PyTorch installation. To try a different sleep length on the small model, reuse its existing cue memory. This command skips all PPO training.

```sh
python src/eleven_sleep.py runs/try192 --wake childhood/eleven/local --widths 64 --variants reversed --steps 192 --device cuda
```

The result goes into `runs/try192/index.json` with its own checkpoints. Rerunning with the same settings verifies and skips completed seeds. Choose a fresh directory for different settings or code. Use `--seeds 1201` for a single run.

To load an integrated network directly from Python with `PYTHONPATH=src`, select its six neural tensors.

```python
import torch
import child_agent
import eleven
import eleven_cache

folder = eleven.ROOT / "cue256"
row = eleven.read_index(folder)["64-1201-reversed"]
device = torch.device("cuda")
saved = eleven_cache.checked_load(folder, row, device)
policy = {name: saved[name] for name in eleven_cache.KEYS}
print(child_agent.bytes_per_agent(policy))
print(eleven.Exam(eleven.Eleven(device), 1201, "reversed").score(policy))
```

To repeat the full study from the supplied bases or verify just the small checkpoints, run

```sh
python run.py eleven --device cuda
python src/eleven_verify.py --widths 64 --device cuda
```

The first command recomputes every follow-up stage in a fresh folder. Use `python src/eleven_cache.py runs/new-bases --device cuda` only to retrain the original ten towns. The [base builder](../../src/eleven_cache.py) also accepts a partially completed cache. Rebuild the tables from the indexes with `python run.py reports`.

Both base sizes, all cue tables, all small checkpoints and all metrics ship with the repository. For the exact larger follow-up networks, download [rl-eleven-wide.zip](https://github.com/tbosier/experiments/releases/download/rl-eleven-v1/rl-eleven-wide.zip), then use `python checkpoints.py /path/to/rl-eleven-wide.zip` and `python src/eleven_verify.py --device cuda`. The importer checks the archive hash and contents before writing any files. GPU kernels and systems can differ slightly on reproduction.
