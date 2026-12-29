# Reproduce the walking experiment

Start in `reinforcement-learning/quadruped`. The saved study is in [results](results/). The MIT license is in the repository root. The code makes no network calls and requires no planner or external robot model.

## Audit the saved experiments

Use a clean Python 3.12 environment.

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install numpy==2.5.4 safetensors==0.8.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python report.py --out runs/rebuilt
for f in REPORT.md trials.csv curves.csv diagnosis.csv; do
    cmp "$f" "runs/rebuilt/$f" || exit 1
done
python viewer.py
```

Open `runs/walk.html` locally. It uses the saved 50 Hz poses and forward kinematics from [the model](robot.py). It shows the first right-knee example for seed 51, with the 1.2 s failure. Drag the time slider or switch controls. Orange marks the affected joint. The rates cover all six seeds.

The audit checks the validation decision, saved initializations against the actual prior weights, actor sizes, all test criteria, diagnosis decisions, and the number of differing replay outcomes. It requires NumPy and Safetensors only.

## Rerun the simulations

Continue in the same environment on a CUDA machine. The saved run used an RTX 5090, Python 3.12.14 and CUDA 13.0. Simulator and optimizer both run on the GPU. Use an empty output directory for each run. The scripts refuse to overwrite trials.

```sh
uv pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
uv pip install mujoco-core==4.2.0 mujoco-warp==4.2.0 warp-lang==1.20.1 numpy==2.5.4
python benchmark.py
python benchmark.py --short
python diagnose.py
python diagnose.py --double
python recheck.py
python report.py --root runs --out runs/fresh
python viewer.py --root runs/double --out runs/fresh/walk.html
```

The original GPU process was restricted to a single low-priority host core. GPU kernel compilation and graph capture can lengthen setup. Training clocks synchronize before and after each 16-update block. They include simulation, sampling and learning. Validation, initialization, test episodes and writing checkpoints are outside those clocks. See the complete [original](results/walk/system.json) and [short](results/short/system.json) elapsed times.

A quick smoke test is `python benchmark.py --out runs/smoke --short --seeds 70`. Full reports require the complete seed lists. Numerical differences across runs can change training and contact outcomes. Even replaying the original actors on the same GPU changed 15 of 15,360 pass/fail outcomes. We save both evaluations. Fresh training can differ by more.

## Mechanics and files

* [Arena](arena.py) runs 5 ms physics steps, four per action. Twelve bounded position commands drive proportional and derivative feedback limited to 24 N·m. The front left failure zeros one motor torque. Gravity rotated by 9° gives an uphill test. The slippery and payload tests use friction 0.26 and an extra 3 kg on the trunk. Leg links have inertia but only feet and trunk collide with the plane. A horizontal shove occurs at 1.8 s.
* [PPO](train.py) uses separate 51–128–128 actor and critic networks with ELU hidden layers. The actor has 12 outputs and 24,716 FP32 values. Its Safetensors file occupies 99,288 bytes including headers. Commands use a Gaussian before tanh. Each update uses four shuffled epochs, eight minibatches per epoch, discount 0.99, GAE 0.95 and clipping 0.2. The short lesson uses the first 32 updates of the original schedule.
* Training rewards forward velocity, upright motion and balance. The foot bonus rewards diagonal swing and stance timing at 2 Hz. Every arm sees the same phase inputs. The success check is separate. Over five seconds the trunk must stay at least 19 cm high, upright component at least 0.62, within 0.75 m of center and end at least 2.5 m forward. At least three feet must each complete two low–high–low cycles. A fall counts immediately.
* [Benchmark](benchmark.py) uses independent start streams for validation and test. The two adaptation arms and scratch use the same critic initialization, exploration and minibatch streams per seed. A new critic and optimizer give the actor sole responsibility for transfer. Held-out tests do not choose the stopping point.
* Each trial has a JSON learning history, actors at zero, 32, selection and cap where applicable, and an NPZ of individual tests. The five learning columns are scaled reward, falls, forward speed, last minibatch value loss and policy KL. Each six-column test array records forward position before failure or at the end, fall, lane departure, qualifying feet, pass and maximum lateral excursion. [Reload checks](recheck.py) measure healthy performance at selection.
* [Diagnosis](diagnose.py) uses condition order healthy, front left, front right, and adds three columns for left response, right response and reflection decision. The single probe uses flex velocity change. The double probe uses extension velocity minus flex velocity. [Protocol](PLAN.md) gives the thresholds. Both tests use scheduled checks. No weights change during testing.
