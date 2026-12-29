# What can a reinforcement learning agent reuse?

These studies follow one question from a shuffled maze to a pilot that learns two jobs. Pick any study. Each starts from saved inputs, so you can skip straight to the question you care about.

**[What if steering reverses mid-flight?](research/controller/)** Three observations of the side jets raised LunarLander success from 0.23% to 41.16% on paired faults. The same rule can mistake a delay for a reversal. [See the five proposals and why candidates were cut](research/controller/REVIEW.md).

**[Transfer experiments](research/RESULTS.md)** ask how much a robot saves by learning an easier skill first. [Stretch](research/stretch/) reached a validation target in 5.03 seconds including practice versus 11.98 from scratch, with lower test accuracy at first qualification. [Explore all 576 steering designs](research/driving/gates/) or [download the leaderboard](https://github.com/tbosier/experiments/releases/download/rl-transfer-lab-v1/tournament.html).

**[Research plan](research/)** asks whether a robot can learn when to trust experience, when to test an unfamiliar situation and which lessons to keep. [Try the dispenser example](https://github.com/tbosier/experiments/releases/download/rl-research-plan-v1/pour.html) or [compare robot kits and simulation options](research/HARDWARE.md).

**[Walking with a failed knee](quadruped/)** tests how much earlier practice is worth. Across six new seeds a short lesson on varied ground brought total training from 4.87 s to 2.90 s. A separate two-command knee check let a left-knee specialist switch sides mid-stride. [Replay the same failure with and without using the response](https://github.com/tbosier/experiments/releases/download/rl-walking-v1/walk.html).

**[LunarLander in wind](lander/reliability/)** compares six frozen pilots across 54,656 development and test flights. Accounting for drift and rotation improved landings in wind from 52.6% to 64.8%. [See the impacts, exits, timeouts and costs](lander/reliability/REPORT.md).

**[Adapting to new physics](lander/adaptation/)** asks when prior practice helps on the very first attempt. Sequential pilots averaged 8.67 further updates on weak thrust versus 69.33 from scratch. [Compare practice, sleep, mixed training and response memories](lander/adaptation/REPORT.md) or [replay the hidden-control tests](https://github.com/tbosier/experiments/releases/download/rl-lander-adaptation-v1/explorer.html).

**[LunarLander control lessons](lander/causal/)** tests whether estimating the effect of each engine helps a pilot learn faster. Across six seeds, ordinary PPO with lessons used 60.8% fewer total actions than scratch PPO. The version with estimated engine effects saved 58.8%. [See the results](lander/causal/REPORT.md) or [reproduce the GPU experiment](lander/causal/REPRODUCE.md).

**[Inventory transfer](inventory-transfer/)** measures how much prior practice it takes to manage 30 warehouses. New training took 0.064 s versus 0.152 s from scratch. Adding the lesson brought the total to 0.136 s. [Explore results by training seed](https://github.com/tbosier/experiments/releases/download/rl-inventory-v1/explorer.html) or [reproduce the GPU experiment](inventory-transfer/REPRODUCE.md).

**[Dispatch maze](dispatch-maze/)** tests whether a reader from the previous game can help a courier learn an eight-stop route. With one agent at a time on a warm GPU, training took 1.69 s from scratch or 1.40 s including the reading lesson. [Watch paired trips](https://github.com/tbosier/experiments/releases/download/rl-dispatch-v1/explorer.html) or [reproduce the experiment](dispatch-maze/REPRODUCE.md).

**[Delayed recall](delayed-recall/)** asks whether a Transformer can recall a customer code after 100 road decisions. We also gave the agent four bytes of persistent storage and trained it to choose what to save. [Inspect the actual bytes](https://github.com/tbosier/experiments/releases/download/rl-recall-v1/explorer.html) or [reproduce the experiment](delayed-recall/REPRODUCE.md).

**[Skill growth](skill-growth/)** tests whether broader practice makes the next game cheaper. Students who practiced 24 related drills won 87.35% on nine new combinations before practicing those games. Students who spent the same time repeating six drills won 12.24%. [Inspect individual learning curves](skill-growth/explorer.html) or [reproduce the GPU experiment](skill-growth/REPRODUCE.md).

**[UnlockPickup](unlock-pickup/)** asks whether the agent can combine lessons that it practiced separately. Giving it a chance to free an occupied pocket helped it learn a locked-room task sooner. [Open the replay viewer locally](unlock-pickup/explorer.html) to inspect individual decisions.

Start with **[Artificial Childhood](childhood/)** for ten new towns, a shorter curriculum and [how much sleep helps](childhood/PRACTICE.md). See [whether task ten is cheaper than task two](lifetime/), [how long scratch, transfer and sleep took](timing/) and [what happened when we froze two specialists](connections/).

With all ten towns available at once, [one joint model](childhood/mixed/) needed only 30 KB of weights to reach 98.55% success. A 302 KB version reached the initial target faster.

We [saved those starting models and moved to town eleven](childhood/eleven/). One reversed rule was enough to break ordinary transfer. The follow-up compares learning a tiny table with integrating it into the weights through offline replay.

In [the return to LunarLander](lander/return/), we measured how much steering and throttle lessons helped PPO, then tested whether a pilot could recover a forgotten skill from 256 saved examples.

In [the notebook study](lander/selection/) we gave those same examples to someone who had never landed. We also tried five ways to choose which moments to remember. The [offline viewer](lander/selection/explorer.html) lets you examine the actual decisions and see which ones each method kept.

## Quick start

The tested setup is Linux x86-64 and Python 3.12. Run from a terminal with Git and Python installed.

```sh
git clone https://github.com/tbosier/experiments.git
cd experiments/reinforcement-learning
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python run.py smoke
```

The smoke run trains tiny maze agents, verifies 56 stored policies, checks the Boolean compiler, flies two Box2D landings and runs a short PPO comparison. It only checks that the parts work. For measured results use the full commands below. No API key, external model, GPU or release download is needed for this path.

Try two questions with the same eight sensor bits. The agent has an extra memory about one specific place.

```sh
python src/sleep_agent.py warehouse 25
python src/sleep_agent.py warehouse 25 --location 533
```

It should say go for the first and change its decision to pause at site 533. Open [the warehouse explorer](compiler/explorer.html) or [the flight recorder](relay/explorer.html) directly in a browser from the local checkout. Both pages work offline.

## Reproduce a result

Run these commands from this folder with the environment active. Each writes to a new directory in `runs/`. Supply `--out path` to choose a fresh folder. Published data stays in place.

The [UnlockPickup training instructions](unlock-pickup/REPRODUCE.md) use a separate JAX and CUDA environment. Its tables and viewer rebuild with the shared `reports` command. The `all` training command covers the PyTorch studies.

| Command | What runs |
|---|---|
| `python run.py test` | Unit tests. One native build test skips if Martin is absent. |
| `python run.py reports` | Regenerate the reports from archived measurements, without training. |
| `python run.py mazes` | [Paired maze transfers, retention, and ten layouts](mazes/) |
| `python run.py curricula` | [63 logic curricula, transfer, rehearsal, and composition](curricula/) |
| `python run.py sleep` | [Consolidation and selective recall](sleep/) |
| `python run.py bench` | [CPU lookup vs integrated controller](sleep/bench/REPORT.md) |
| `python run.py compiler` | [Portable memory compiler and generalization tests](compiler/) |
| `python run.py lander --workers 4` | [LunarLander lessons and matched PPO](lander/) |
| `python run.py revisit --device cuda` | [Return to LunarLander](lander/return/) with saved lessons, separate pilots, shared weights and offline replay. Uses one Box2D process. |
| `nice -n 15 python run.py notebooks --device cuda` | [Learn or relearn from the same examples](lander/selection/), then compare memory selection methods. Requires CUDA and one Box2D process. [Rebuild one policy](lander/selection/REPRODUCE.md) for a smaller run. |
| `python run.py relay --workers 4` | [Drift Relay transfer, offline replay, and fresh landings](relay/) |
| `python run.py connections --workers 4` | [Train or cut the links between frozen specialists, retest both lessons and compare 144 pairs](connections/) |
| `python run.py timing --device cuda --workers 4` | [Time one flight pilot at a time and check retention at three sleep checkpoints](timing/). Use `--device cpu` for a CPU run. |
| `python run.py lifetime --workers 4` | [Ten tasks, skill libraries, replay, compression and restarts](lifetime/) |
| `python run.py childhood --device cuda` | [Six lessons, ten towns, repeated practice and offline replay](childhood/). Uses CUDA when available. |
| `python run.py eleven --device cuda` | [Town eleven](childhood/eleven/) from the cached ten-town models. Defaults to CUDA. |
| `python run.py all --device cuda` | Train all ten studies and the town eleven and LunarLander follow-ups using each study’s bundled starting state. |

The full workloads are much larger than the smoke run. For CPU-only training use `python run.py all --device cpu`. The childhood study will take considerably longer on CPU. The notebook study uses CUDA graphs, so only `all --device cuda` includes its training. Its reports still rebuild on CPU. For accelerated training, install a CUDA-enabled build of PyTorch 2.14.1 instead of the CPU wheel above, then use e.g. `python run.py relay --device cuda`. The original runs used a 5090 with CUDA 13.0 and a Ryzen 9 5900X. The Box2D studies use Linux process workers on CPU. Reduce `--workers` if memory is limited. The source is shared in [src](src/). Each study links its main scripts.

## What’s included?

- Each study contains a short overview, a design note, a report, raw measurements and configuration. The reports describe the original runs. Random streams, PyTorch kernels, numerical precision and hardware can change retraining results. Rebuilding a report and retraining an agent answer different questions.
- We use the published checkpoints at study boundaries so each comparison starts from the same prior even if earlier training varies. For example, the logic study uses the saved second-maze network. The sleep study includes the exact reader and controller slices in [sleep-inputs.safetensors](curricula/sleep-inputs.safetensors). The flight study reuses all 12 landing runs. `all` runs these as independent studies.
- The model prompts, replies, and measured call times are saved. All commands above replay those replies locally. A new planner invocation can use service quota and produce a different plan. Only run the standalone proposal scripts if you want to make a new proposal. The optional native compiler uses [Martin](https://github.com/tbosier/martinLang) via `MARTIN_BIN` or `PATH`. Use `python run.py compiler --native` to test it.
- Extra neural checkpoints are [release downloads](https://github.com/tbosier/experiments/releases/tag/rl-v1). Use them only to inspect all the original networks or replay their exact actions. Download a ZIP, then run `python checkpoints.py /path/to/rl-mazes.zip`, substituting the file you chose. The importer checks the [published SHA-256 and file list](checkpoints.json). It leaves existing files alone. Retraining produces these checkpoints too.

If something differs, please share the command, Python and Torch versions, device and result in [Discussions](https://github.com/tbosier/experiments/discussions).
