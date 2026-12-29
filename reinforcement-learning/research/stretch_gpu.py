"""Raw CUDA stepping check. Supply the models directory from hello-robot/stretch_mujoco."""

import argparse
import json
import time
from contextlib import chdir
from pathlib import Path

import mujoco as mj
import mujoco_warp as mw
import numpy as np
import warp as wp


@wp.kernel
def record_flags(current: wp.array(dtype=wp.int32), seen: wp.array(dtype=wp.int32)):
    i = wp.tid()
    seen[i] = seen[i] | current[i]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("models", type=Path)
    cli.add_argument("--worlds", type=int, default=128)
    cli.add_argument("--out", type=Path, default=Path("runs/stretch.json"))
    args = cli.parse_args()
    n = args.worlds
    if n < 4 or n % 4:
        cli.error("world count must be a positive multiple of four")
    wp.config.quiet = True
    wp.init()
    wp.set_device("cuda:0")
    start = time.perf_counter()
    with chdir(args.models):
        xml = Path("scene.xml").read_text()
        if 'file="stretch.xml"' not in xml:
            raise ValueError("Unexpected scene, check the source revision")
        robot = mj.MjModel.from_xml_string(
            xml.replace('file="stretch.xml"', 'file="stretch_mj_3.3.0.xml"')
        )
    model = mw.put_model(robot)
    initial = mj.MjData(robot)
    mj.mj_resetDataKeyframe(robot, initial, robot.key("home").id)
    data = mw.put_data(robot, initial, nworld=n, nconmax=128, njmax=512)
    ctrl = data.ctrl.numpy()
    # Four equally sized groups. One change per group relative to the home control.
    size = n // 4
    ctrl[size : 2 * size, robot.actuator("lift").id] = 0.44
    ctrl[2 * size : 3 * size, robot.actuator("gripper").id] = 0.026
    for side in ("left", "right"):
        ctrl[3 * size :, robot.actuator(side + "_wheel_vel").id] = 3.0
    data.ctrl.assign(ctrl)
    flags = wp.zeros(n, dtype=wp.int32)

    def step():
        mw.step(model, data)
        wp.launch(record_flags, dim=n, inputs=[data.overflow, flags])

    step()
    wp.synchronize()
    with wp.ScopedCapture() as capture:
        step()
    wp.synchronize()
    meta = {
        "gpu": wp.get_device().name,
        "mujoco": mj.__version__,
        "mujoco_warp": mw.__version__,
        "warp": wp.__version__,
        "worlds": n,
        "controls": int(robot.nu),
        "step_s": robot.opt.timestep,
        "setup_s": time.perf_counter() - start,
        "blocks": [],
    }
    for _ in range(3):
        start = time.perf_counter()
        for _ in range(500):
            wp.capture_launch(capture.graph)
        wp.synchronize()
        seconds = time.perf_counter() - start
        q = data.qpos.numpy()
        v = data.qvel.numpy()
        if not (np.isfinite(q).all() and np.isfinite(v).all()):
            raise ValueError("nonfinite state")

        def groups(x, size=size):
            return np.mean(x.reshape(4, size), axis=1).astype(float).round(6).tolist()

        result = {
            "wall_s": seconds,
            "steps_per_second": n * 500 / seconds,
            "time": float(data.time.numpy()[0]),
            "lift": groups(q[:, robot.joint("joint_lift").qposadr[0]]),
            "gripper": groups(q[:, robot.joint("joint_gripper_slide").qposadr[0]]),
            "base_xy_displacement": groups(
                np.linalg.norm(q[:, :2] - initial.qpos[:2], axis=1)
            ),
            "flags_seen": np.unique(flags.numpy()).tolist(),
        }
        print(result, flush=True)
        meta["blocks"].append(result)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(meta, indent=2) + "\n")
    if flags.numpy().any():
        raise RuntimeError("Inspect solver flags before reporting throughput.")
    if not np.allclose(data.time.numpy(), 1501 * robot.opt.timestep, atol=1e-4):
        raise RuntimeError("Simulation clocks disagreed")
    last = meta["blocks"][-1]
    assert abs(last["lift"][0] - last["lift"][1]) > 0.01
    assert abs(last["gripper"][0] - last["gripper"][2]) > 0.005
    assert last["base_xy_displacement"][3] > last["base_xy_displacement"][0] + 0.02


if __name__ == "__main__":
    main()
