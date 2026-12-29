"""Smoke-test installed MuJoCo scenes on CUDA, without training or downloading assets."""

import argparse
from importlib.util import find_spec
from pathlib import Path

import mujoco as mj
import mujoco_warp as mw
import numpy as np
import warp as wp


def check(path):
    host = mj.MjModel.from_xml_path(str(path))
    changes = []
    if host.opt.solver == mj.mjtSolver.mjSOL_PGS:
        host.opt.solver = mj.mjtSolver.mjSOL_NEWTON
        changes.append("PGS to Newton")
    model = mw.put_model(host)
    if path.parent.name == "aloha_pot":
        start = mj.MjData(host)
        mj.mj_resetDataKeyframe(host, start, host.key("neutral_pose").id)
        mj.mj_normalizeQuat(host, start.qpos)
        data = mw.put_data(host, start, nworld=4, nconmax=512, njmax=2048)
        changes.append("neutral pose, expanded buffers")
    else:
        data = mw.make_data(host, nworld=4, nconmax=128, njmax=512)
    flags = 0
    for _ in range(4):
        mw.step(model, data)
        wp.synchronize()
        flags |= int(np.bitwise_or.reduce(data.overflow.numpy()))
    if flags:
        raise RuntimeError(f"physics limits flagged {flags}")
    if not np.allclose(data.time.numpy(), 4 * host.opt.timestep):
        raise RuntimeError("simulation clock did not advance correctly")
    if not all(np.isfinite(a.numpy()).all() for a in (data.qpos, data.qvel)):
        raise RuntimeError("nonfinite state")
    return host.nq, host.nv, host.nu, ", ".join(changes) or "as supplied"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gym-assets", type=Path)
    args = parser.parse_args()
    if not args.gym_assets:
        spec = find_spec("gymnasium")
        if not spec or not spec.origin:
            parser.error(
                "Install Gymnasium or pass --gym-assets pointing at envs/mujoco/assets."
            )
        args.gym_assets = Path(spec.origin).parent / "envs/mujoco/assets"
    wp.config.quiet = True
    wp.init()
    if not wp.is_cuda_available():
        raise RuntimeError("This check requires CUDA.")
    wp.set_device("cuda:0")
    root = Path(mw.__file__).parent / "test_data"
    print("Four worlds, four physics steps each. Counts are nq, nv and nu.", flush=True)
    failures = 0
    for label, base, names in (
        ("Warp", root, ("humanoid/humanoid", "aloha_pot/scene", "mug/mug")),
        (
            "Gymnasium",
            args.gym_assets,
            ("walker2d_v5", "humanoid", "reacher", "pusher_v5"),
        ),
    ):
        for name in names:
            try:
                print("PASS", label, name, *check(base / f"{name}.xml"), flush=True)
            except (RuntimeError, OSError, ValueError, KeyError) as exc:
                failures += 1
                print(
                    "FAIL",
                    label,
                    name,
                    type(exc).__name__,
                    str(exc).splitlines()[:1],
                    flush=True,
                )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
