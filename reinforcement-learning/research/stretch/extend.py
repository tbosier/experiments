"""Repeat fresh PPO on the same seeds, measuring a longer training curve."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import warp as wp
from benchmark import load_actor, save_actor
from reach import DEVICE, PPO, WORLDS, Stretch, evaluate, now

CAP = 48


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("models", type=Path)
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--out", type=Path, default=Path("runs"))
    args = cli.parse_args()
    pair = args.out / str(args.seed)
    original = json.loads((pair / "metrics.json").read_text())
    root = pair / "extended"
    root.mkdir(exist_ok=False)

    start = perf_counter()
    wp.config.quiet = True
    wp.init()
    wp.set_device(DEVICE)
    torch.cuda.set_stream(torch.cuda.Stream())
    wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    env = Stretch(args.models)
    warmup = PPO(9991)
    warmup.update(env, False)
    meta = {
        "seed": args.seed,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "setup_including_one_warmup_update_s": now() - start,
        "sha256": {
            name: hashlib.sha256(
                Path(__file__).with_name(name).read_bytes()
            ).hexdigest()
            for name in ("reach.py", "benchmark.py", "extend.py", "FOLLOWUP.md")
        },
    }
    assert meta["sha256"]["reach.py"] == original["sha256"]["reach.py"]
    learner = PPO(args.seed)
    times, rewards, checks = [], [], []
    selected = None
    keep = {0, 8, 16, CAP}
    for update in range(CAP + 1):
        if update:
            t = now()
            rewards.append(learner.update(env, target=True))
            times.append(now() - t)
        if update % 2:
            continue
        t = now()
        score, _ = evaluate(env, learner.actor, 20000 + args.seed)
        checks.append(dict(update=update, seconds=now() - t, **score))
        print(update, "successes", score["successes"], flush=True)
        if selected is None and score["successes"] >= WORLDS * 0.9:
            selected = update
            keep.add(update)
        if update in keep:
            save_actor(learner.actor, root / f"scratch-{update}.npz")
    chosen = selected if selected is not None else CAP
    meta.update(
        updates=CAP,
        seconds=times,
        reward=rewards,
        validation=checks,
        first_pass=selected,
        tested_selection=f"scratch_{chosen}",
    )
    meta["test"] = {}
    trials = {}
    for step in sorted({16, chosen, CAP}):
        name = f"scratch_{step}"
        checkpoint = f"scratch-{step}"
        net = load_actor(root / f"{checkpoint}.npz")
        t = now()
        score, arrays = evaluate(env, net, 30000 + args.seed)
        meta["test"][name] = dict(checkpoint=checkpoint, seconds=now() - t, **score)
        trials.update({f"{name}_{k}": v for k, v in arrays.items()})
    np.savez_compressed(root / "trials.npz", **trials)
    meta["wall_s"] = now() - start
    print(
        args.seed, "selected", selected, "test", meta["test"], "elapsed", meta["wall_s"]
    )
    (root / "metrics.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
