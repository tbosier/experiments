# What can we use today?

## Split the work by workload

| MacBook Pro | RTX 5090 desktop |
|---|---|
| Derive the exact limits for small cases. Search through a short list of explicit rules and identify cases where each should fail. Generate paired tests and independently verify scores from frozen models. | Run both small and large GPU simulations. Fit policies, critics and predictors. Compare methods across paired seeds, including controls and ablations. Profile inference and background consolidation together. |
| Run small serial simulators when unavoidable, such as our [Box2D lander tests](../lander/reliability/). | Keep the host CPU free of avoidable simulation and training work. Keep action selection, physics and rollout buffers on the GPU where supported. |

A candidate leaves the Mac with an equation, assumptions, a counterexample, a test against an exact answer, expected cost and a prediction recorded before the GPU test. The GPU run returns the configuration, code revision, seed lists, checkpoints, outcome per attempt, full timing breakdown and storage. The Mac rebuilds the tables. Compare training times on the same device. The Mac does not need a second AI subscription.

## Local simulation inventory

**Already used for learning.** The [quadruped](../quadruped/) has checkpoints and a GPU simulator. [LunarLander](../lander/adaptation/) is a useful control for hidden changes, with a CPU physics driver. [Skill Growth](../skill-growth/) and [UnlockPickup](../unlock-pickup/) test held-out compositions. [Town eleven](../childhood/eleven/) tests exceptions to remembered rules. [Inventory transfer](../inventory-transfer/) provides a nonrobotic test of decision-making under delays and uncertainty.

**Local model files tested on CUDA.** We loaded four copies of each model and advanced each through four physics steps. All seven checks passed with the settings below. We verified finite positions and velocities, elapsed simulation time and physics overflow flags. This says nothing yet about stable walking, grasp success or usable simulator speed.

| Scene | Controls | What it could test |
|---|---:|---|
| Gymnasium Walker2d | 6 | Simple biped gait and changed leg dynamics in a plane |
| MuJoCo Warp humanoid | 21 | Three-dimensional balance and carrying a rigid load |
| Gymnasium humanoid | 17 | Alternate body. Switched its unsupported PGS solver to Newton for this check. This changes the benchmark. |
| Gymnasium Reacher | 2 | Coordinate transforms |
| Gymnasium Pusher | 7 | Contact and friction changes |
| Warp ALOHA pot scene | 14 | Two arms and a movable object. Used its neutral pose and expanded contact and constraint buffers. |
| Warp mug | 0 | Separate rigid object with collision geometry. No dispenser or liquid dynamics. |

Reproduce in a fresh environment with CUDA and Python 3.12. The local verification used Gymnasium assets from an existing separate environment, supported by `--gym-assets PATH_TO_ENVS_MUJOCO_ASSETS`.

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install gymnasium==1.2.3 mujoco-core==4.2.0 mujoco-warp==4.2.0 warp-lang==1.20.1 numpy==2.6.0
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python check_scenes.py
```

The test reads models from installed packages. No third-party robot assets are bundled here. The [MuJoCo Warp API](https://mujoco.readthedocs.io/en/stable/mjwarp/api.html) exposes GPU model and simulation data.

**Follow-up with Stretch 3.** [The CUDA check](STRETCH.md) ran 128 copies of Hello Robot's table scene. The base, lift and gripper responded to commands. This gives us a way to study navigation and arm coordination before adding biped balance. The full kitchen and camera pipeline still needs a separate evaluation.

**Additional setup.** The [RUABench download instructions](https://ruabench.github.io/docs/installation.html) require an Isaac environment and separate scene assets. We have not run it. The first integration test should confirm that the local GPU can load F-DEV-01 in isolation and read its score. Keep its official evaluation separate from the simpler dispenser experiment. A whole-body kitchen, fluid model and human handoff are additional work.

## A shopping shortlist

USD list prices checked 29 December 2026. Options, assembly, shipping, duties and tax can change the total. These are manufacturer and retailer listings. We have not tested the hardware.

| Hardware | Listed price | Fit for this program |
|---|---:|---|
| [SO-101 follower kit](https://forgemotionlabs.com/products/so-101-follower-arm-kit) | $184.99 | Single desktop arm and gripper with USB controller, frame and power supply. Assembly required. The camera mount is included. Budget separately for a camera. |
| [SO-101 leader and follower](https://www.makermods.ai/so101-buy) | $299 | The listing includes two cameras. Demonstrate motions with the leader and practice them on the follower. My first choice for cup handling. |
| [Open Duck Mini project](https://github.com/apirrone/Open_Duck_Mini/tree/v2) | Project target under $400 in parts | DIY biped with [MuJoCo environments](https://github.com/apirrone/Open_Duck_Playground) and an [onboard Pi runtime](https://github.com/apirrone/Open_Duck_Mini_Runtime). Good for walking. No grasping arm. The estimate is a parts target, excluding tools and labor. |
| [OpenDuck kit listing](https://navbot.com/products/openduck-mini-desktop-reinforcement-learning-robot-kit?variant=44908708790342) | $599 | Verify exact model compatibility before paying. The vendor advertises 16 actuated joints. Require the matching model, motor mapping and supported runtime. |
| [Hiwonder TonyPi](https://www.hiwonder.com/products/tonypi) or [AiNex](https://www.hiwonder.com/products/ainex) | $599.99 or $729.99 displayed | Educational humanoids. AiNex advertises ROS, Python and a Pi. Confirm whether the quoted kit includes the desired hands, usable sensor feedback and direct joint control. A programmable gait sequence does not establish access for learned balance control. |
| [Unitree R1 Air and R1](https://www.unitree.com/R1/) | $4,900 and $5,900 | Treat the developer version and useful hands as separate procurement questions. [Unitree directs programming and SDK users to EDU sales](https://shop.unitree.com/products/unitree-r1). We have no confirmed price for an appropriate full research system. |
| [Hello Robot Stretch 4](https://hello-robot.com/purchase/) | $29,950 | Mobile manipulator on wheels. The [v0.5 simulator](https://forum.hello-robot.com/t/stretch-mujoco-v0-5-release/1344) models the earlier Stretch 3. We can run that simulation without purchasing hardware. |

If the main interest is locomotion, rehearse the target biped in its own simulator and verify the runtime before buying. If the main interest is getting water, start with the arm and empty lightweight cups. A wheeled base can isolate navigation and arm coordination before adding balance. No small robot in this table is a demonstrated kitchen-to-person water service.

## What belongs onboard?

Our [walking actor](../quadruped/) has 24,716 FP32 values. That is **98,864 weight bytes**. Its dense layers require 51×128 + 128×128 + 128×12 = 24,448 multiply-accumulates per action, about 1.22 million per second at 50 Hz. This excludes state estimation, vision, communications, memory and scheduling. The quadruped weights do not fit the body or controls of these bipeds. Train a policy for the actual body and benchmark its complete loop.

Keep motor timing, local limits, stabilization and the response to stale commands onboard. Use the desktop for training, heavy perception and planning. Send timestamped high-level targets and upload validated policy versions when idle. A tabletop SO-101 can instead use a direct USB connection. [ROS control documentation](https://control.ros.org/humble/doc/ros2_control/controller_manager/doc/userdoc.html) explains the importance of low timing jitter. Measure delay and packet loss in simulation before trusting the network.

Before purchase ask for timestamped joint position and velocity, IMU access, achievable read/write rates, control modes, actuator limits, calibration files, the correct simulation model, a supported stop mechanism, and spare-part availability. Before any free walking, validate a local fallback with the robot supported. Keep failure injection, falls, hot liquids and human handoffs out of the early hardware tests.
