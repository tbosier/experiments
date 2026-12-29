# Reproduction and data guide

Work in `reinforcement-learning/delayed-recall`. The [main plan](PLAN.md) precedes training on the 16 reported seeds. [Attention ranking](WRITE-TEST.md) and [writer training](WRITER.md) are exploratory follow-ups.

## Check results without training

Python 3.12 with NumPy 2.5 can check the archived hashes, read the observations, verify the matched cases and regenerate all tables, the SVG and the offline viewer.

```sh
python archive.py
python report.py --out runs/rebuilt
diff -u REPORT.md runs/rebuilt/REPORT.md
```

Open [explorer.html](explorer.html) in a browser. It includes eight predetermined groups of four matched trials for all 16 readers. The controls select actual saved results.

## Replay on the GPU

We used Linux, Python 3.12, JAX 0.11.2 with CUDA 13 and one NVIDIA GeForce RTX 5090. The recurrent cell, serialization helpers and GPU guard come from the sibling [UnlockPickup study](../unlock-pickup/). Use that environment or create a fresh one.

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r ../unlock-pickup/requirements.txt
export PYTHONPATH=../unlock-pickup
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$PWD/runs/jax-cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python examine.py --root results --verify
python retention.py verify --root results
python writer.py verify --root results
```

These commands replay all 192 endpoint policies and both sets of stored memories. The GPU guard disallows training on the CPU. Training uses the JAX default dot precision. For independent test and storage experiments we set the matrix multiplication precision to highest. Under default precision, evaluating the last query alone and evaluating every query in one pass produced small differences in probabilities. The higher precision passed the original checks. A different GPU or kernel selection can still change sampled decisions near ties.

### Optional checkpoints

```sh
mkdir -p runs/downloads
gh release download rl-recall-v1 --repo tbosier/experiments --pattern 'recall-*.zip' --dir runs/downloads
python archive.py runs/downloads/recall-*.zip
python examine.py --root results --verify --states
```

The [release](https://github.com/tbosier/experiments/releases/tag/rl-recall-v1) contains the validation-selected policies, pilot weights and training states. Restoration checks digests from [the inventory](results/files.csv) and [archive metadata](results/archives.json). The last command checks all 384 main endpoint and selected policies and verifies the endpoint optimizer steps. The four pilot seeds are excluded from every reported comparison.

## Run new simulations

Use a fresh checkout or a fresh output directory for a new experiment. The default training command reuses completed phases in `runs/` after checking their files, seeds and parent hash. Changing hyperparameters or code requires a separate working directory.

```sh
python run_study.py --pilot
python run_study.py
python bank.py
python examine.py --states
python retention.py write
python retention.py read
python writer.py write
python writer.py read
python report.py --root runs --out runs/new-report
```

The pilot command is optional. Writing and reading are deliberately separate processes. Model execution and generating the simulated observations use CUDA. File operations and reporting use the host. The pilot covered cold compilation on the original machine. The main timings exclude setup. The optional states contain parameters and Adam state. Each update is a complete batch of episodes and its RNG is derived from seed, stage and update. There is no carried environment state across updates.

## Exact design

- [courier.py](courier.py) encodes role, customer, code and arrow as separate one-hot features. No positional signal is supplied. Each road move earns 0.04 if correct. A correct final code earns 1. Sampling uses independent Gumbel noise. Future observations are independent of actions, so the GPU can generate the entire trip first and calculate all causal decisions together. Customer questions and the correct code are held out of earlier inputs. The model never sees the scoring target. The [evaluation](examine.py) verifies that changing the final customer does not change earlier logits and compares last-query probabilities with full-pass probabilities.
- PPO uses four full-batch passes, Adam, a global gradient norm cap of 0.5 and learning rate `0.002 * (1 - 0.85 * update / 256)`, indexed from zero. Policy ratios are clipped to 0.8–1.2. GAE uses discount 0.99 and lambda 0.95. For each student and step, advantages are standardized across the 128 episodes. Road and delivery losses each get half the weight. Each combines the clipped policy objective, squared value error weighted by 0.25 and entropy bonus weighted by 0.01. There are no demonstration trajectories.
- [run_study.py](run_study.py) trains four independent agents in parallel. Batch folders 801, 805, 809 and 813 each contain four successive seeds. All architectures get matched task draws and action noise for a given seed and stage. Transformer variants start with identical parameters. The slow GRU spreads its initial update biases from zero to log(100). A transfer run loads the paired eight-move endpoint and starts a new optimizer, using the same long-game draws as direct training.
- [bank.py](bank.py) enumerates all assignments, questions and requested positions. The remaining order is randomized. In each quartet only the requested code varies. Test RNG streams are independent of training. Values and roads can recur in this finite game. Validation chooses the first confirming checkpoint. Testing does not select weights.
- [retention.py](retention.py) compiles attention ranks and creates shuffled streams. [writer.py](writer.py) learns 20 priorities by sampling four arrivals without replacement using Gumbel perturbations. The log probability sums the four conditional log probabilities. The reader stays frozen. Only binary delivery reward enters the policy gradient. The shuffled control shifts rewards by one episode within a batch. The frequency control uses the same training streams. Every test writer uses deterministic ranks and a four-slot buffer.
- The numerical test of storage persistence is a round trip through actual files. In a fresh process the reader receives four observation bytes and a single question. The scorer uses the answers separately. Its input contains no hidden state from the original trip.

## File formats

Each [main batch](results/main/) has `short`, `direct` and `transfer` phases. A Safetensors file contains a leading axis of four policies. The last output column is the value estimate. The other four predict action logits. Each phase has a JSON record with timings and hashes. In `scores.npz`, `val` is correctness by check, student and case. `selected` indexes the stopping check. `seconds` is per training block. `train` stores sampled delivery rate, road rate and mean loss by update and student.

[Audit arrays](results/audit/) hold sampled actions by student and case for each test. `road_hits` contains correct counts across 256 journeys. Final probabilities and Transformer attention to the first four tokens are also saved as FP16 for inspection. These reduced-precision diagnostics never determine a sampled action.

[Test files](results/test/) include a raw four-byte note record per case. Integers 0–15 encode `4 * customer + code`, 16–19 encode arrows and 20–23 are questions. Indices start at zero. [Initial storage tests](results/retention/) and [follow-ups](results/writer/) use `memory-*.bin` with shape [4 students, 4 rules, 4096 cases, 4 bytes]. `answers.npy` has shape [16 students, 4 rules, 4096 cases]. See `WRITERS` and `EXTRA` in [analysis_tables.py](analysis_tables.py) for the ordering. Each follow-up fit stores sampled rewards, notes retained, final logits, counts and compiled ranks.
