"""Run one paired Stretch pilot seed. All learning and simulated ticks use CUDA."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import mujoco_warp as mw
import numpy as np
import torch
import warp as wp
from reach import (
    DEVICE,
    HOLD,
    HORIZON,
    PPO,
    TICKS,
    TOLERANCE,
    WORLDS,
    Stretch,
    actor,
    evaluate,
    now,
    proportional,
)

LESSON = 8


def weight_bytes(model):
    return sum(p.numel() * p.element_size() for p in model.parameters())


def save_actor(net, path):
    np.savez(path, **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()})


def load_actor(path):
    net = actor()
    with np.load(path) as saved:
        net.load_state_dict(
            {k: torch.as_tensor(v, device=DEVICE) for k, v in saved.items()}
        )
    return net


def train(env, seed, arm, root):
    source = arm == "source"
    prior = (
        load_actor(root / f"source-{LESSON}.npz").state_dict()
        if arm == "transfer"
        else None
    )
    learner = PPO(seed + (1000 if source else 0), prior)
    cap = LESSON * 2 if arm == "scratch" else LESSON
    rewards, times, checks = [], [], []
    selected = None
    for step in range(cap + 1):
        if step:
            start = now()
            rewards.append(learner.update(env, target=not source))
            times.append(now() - start)
        if step % 2:
            continue
        path = root / f"{arm}-{step}.npz"
        save_actor(learner.actor, path)
        if source:
            continue
        start = now()
        score, _ = evaluate(env, learner.actor, 20000 + seed)
        checks.append(dict(update=step, seconds=now() - start, **score))
        if selected is None and score["successes"] >= 0.9 * WORLDS:
            selected = step
    print(arm, "seconds", sum(times), "first pass", selected, flush=True)
    return {
        "updates": cap,
        "reward": rewards,
        "seconds": times,
        "validation": checks,
        "first_pass": selected,
        "raw_actor_bytes": weight_bytes(learner.actor),
        "raw_critic_bytes": weight_bytes(learner.critic),
        "actor_file_bytes": path.stat().st_size,
    }


def test(env, seed, arms, root):
    stats, trajectories = {}, {}

    def run(name, checkpoint, far=True, reduced=True, frozen_error=False):
        policy = (
            proportional
            if checkpoint is None
            else load_actor(root / f"{checkpoint}.npz")
        )
        start = now()
        score, arrays = evaluate(env, policy, 30000 + seed, far, reduced, frozen_error)
        stats[name] = dict(checkpoint=checkpoint, seconds=now() - start, **score)
        trajectories.update({f"{name}_{k}": v for k, v in arrays.items()})
        print(name, score["successes"], flush=True)

    prior = f"source-{LESSON}"
    run("source", prior, False, False)
    run("far_only", prior, True, False)
    run("reduced_only", prior, False, True)
    run("frozen_error", prior, frozen_error=True)
    run("proportional", None)
    for arm in ["scratch", "transfer"]:
        row = arms[arm]
        chosen = row["first_pass"]
        if chosen is None:
            chosen = row["updates"]
        steps = sorted({0, LESSON // 2, LESSON, chosen, row["updates"]})
        row["tested_selection"] = f"{arm}_{chosen}"
        for step in steps:
            run(f"{arm}_{step}", f"{arm}-{step}")
        run(f"{arm}_retention", f"{arm}-{LESSON}", False, False)
    np.savez_compressed(root / "trials.npz", **trajectories)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()
    root = args.out / str(args.seed)
    root.mkdir(parents=True, exist_ok=False)

    start = perf_counter()
    wp.config.quiet = True
    wp.init()
    wp.set_device(DEVICE)
    torch.cuda.set_stream(torch.cuda.Stream())
    wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    env = Stretch(args.models)
    # Exercise the optimizer and physics once with an independent, discarded agent.
    warmup = PPO(9991)
    warmup.update(env, False)
    meta = {
        "seed": args.seed,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "mujoco": mj.__version__,
        "mujoco_warp": mw.__version__,
        "warp": wp.__version__,
        "numpy": np.__version__,
        "physics_dt": env.dt,
        "ticks_per_control": TICKS,
        "controls_per_episode": HORIZON,
        "episodes_per_update": WORLDS,
        "hold_samples": HOLD,
        "tolerance_m": TOLERANCE,
        "origin_m": env.origin.tolist(),
        "setup_including_one_warmup_update_s": now() - start,
        "sha256": {
            name: hashlib.sha256(
                Path(__file__).with_name(name).read_bytes()
            ).hexdigest()
            for name in ("reach.py", "benchmark.py", "PLAN.md")
        },
    }
    order = ["scratch", "transfer"]
    if args.seed % 2 == 0:
        order.reverse()
    arms = {arm: train(env, args.seed, arm, root) for arm in ["source", *order]}
    meta["training"] = arms
    meta["test"] = test(env, args.seed, arms, root)
    meta["wall_s"] = now() - start
    print(args.seed, "elapsed", meta["wall_s"], flush=True)
    (root / "metrics.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
