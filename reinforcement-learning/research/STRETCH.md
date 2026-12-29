# Can we use Stretch to test skill transfer?

**Yes for a first mobile manipulation experiment.** Stretch 3 has a wheeled base and a gripper. This lets us study whether a robot can park in a useful pose, grasp an object and move it through an unfamiliar room before we add the difficulty of balancing on two legs. The [v0.5 release](https://forum.hello-robot.com/t/stretch-mujoco-v0-5-release/1344) supports depth and color cameras, lidar and randomized RoboCasa kitchens.

The [first learning test](stretch/) now includes six paired training seeds, saved actors and a proportional control comparison. This page describes the earlier compatibility check.

## What ran on the 5090

We ran [the table scene](https://github.com/hello-robot/stretch_mujoco/blob/c78d6a1cd79bb5ead1b679610299563c1a91124a/stretch_mujoco/models/scene.xml) with a dock, a box and a cylinder. MuJoCo 4.2.0 rejected the default robot because the mesh volume of `base_link_2` was too small. We used the vendor's [alternate XML](https://github.com/hello-robot/stretch_mujoco/blob/c78d6a1cd79bb5ead1b679610299563c1a91124a/stretch_mujoco/models/stretch_mj_3.3.0.xml) with the same scene and stepped it directly in MuJoCo Warp. The only change to the scene was the choice of robot file, in memory.

Four groups of 32 simulated robots started at the same home keyframe. We held their controls fixed. The last three groups each received a different command relative to home. After about three simulated seconds the group means were as follows.

| Command changed | Measurement | Home | Changed |
|---|---|---:|---:|
| Lift | Lift joint position | 58.9 cm | 42.6 cm |
| Gripper | Slide joint position | ~0 mm | 24.8 mm |
| Both wheels | Distance from base start in the floor plane | 0.30 cm | 11.76 cm |

The [raw results](stretch-gpu.json) include three consecutive blocks of 500 physics ticks per world, each tick lasting 2 ms of simulated time. Timed blocks took 0.420, 0.346 and 0.271 s, or **1.036 s total for 192,000 world steps**. Median aggregate rate was about 185,200 physics steps/s. Model loading, data setup, the first tick and graph capture took another 4.70 s with most kernels cached. A cold start can take minutes. No overflow flags appeared. We checked the simulation clocks and sampled position and velocity finiteness at block boundaries.

This is a short compatibility check. The 128 copies cover just four fixed commands. The [regular server](https://github.com/hello-robot/stretch_mujoco/blob/c78d6a1cd79bb5ead1b679610299563c1a91124a/stretch_mujoco/mujoco_server.py#L371-L384) paces its physics to real time. We bypassed the server and its control callback, used raw actuator commands and omitted rendering, kitchens, resets and learning. These timings cannot establish training speed, grasp quality, or equivalence to the standard controller.

## Reproduce

Use the Python 3.12 CUDA environment in [the hardware notes](HARDWARE.md). The following commands run from this directory. The upstream assets keep their original license and stay under the ignored `runs/` directory.

```sh
revision=c78d6a1cd79bb5ead1b679610299563c1a91124a
mkdir -p runs
curl -fL "https://codeload.github.com/hello-robot/stretch_mujoco/tar.gz/$revision" -o "runs/stretch-$revision.tar.gz"
tar -xzf "runs/stretch-$revision.tar.gz" -C runs "stretch_mujoco-$revision/stretch_mujoco/models" "stretch_mujoco-$revision/LICENSE"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python stretch_gpu.py "runs/stretch_mujoco-$revision/stretch_mujoco/models" --worlds 128 --out runs/stretch.json
```

For a later comparison with the complete RoboCasa stack, use an isolated environment. Its [project definition](https://github.com/hello-robot/stretch_mujoco/blob/c78d6a1cd79bb5ead1b679610299563c1a91124a/pyproject.toml) pins MuJoCo 3.2.6.

## First learning test

1. Train parking, reaching, closing the gripper and placing an empty cup separately. Reserve the complete trip and entire layouts for evaluation. Use state observations first.
2. Compare fresh PPO, a jointly pretrained policy and composed skills. Hold observations, action limits, task order and evaluation seeds fixed. Measure first-attempt success with frozen weights. Count collisions, failed grasps and drops. Check whether parking left the target reachable.
3. Change one thing such as cup friction. Give branches the same experience, then compare no update, short-term adaptation, external notes, offline distillation and replay. Restart with and without notes. Test the same scene, an unseen layout and a previously mastered layout.
4. Report actions, updates, seconds, bytes and reliability at the same criterion. Include the cost of the initial lessons and sleep. Before scaling up, verify closed-loop trajectories against the official simulator and measure the camera cost. Test filling separately with [RUABench](https://ruabench.github.io/docs/fill-cup.html).
