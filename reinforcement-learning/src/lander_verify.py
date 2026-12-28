"""Reconstruct the two specialists on CPU and evaluate the handoff on fresh starts."""

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from lander_drills import fuse
from lander_ppo import EVAL_SEEDS, FINAL_SEEDS, configure, envs, evaluate, model

STARTS = list(range(1917010, 1917110))


def restore(folder, name):
    spec = {
        "steering": (32, 3),
        "throttle": (32, 2),
        "combined": (64, 4),
        "policy": (64, 4),
    }
    net = model(*spec[name])
    net.load_state_dict(load_file(folder / (name + ".safetensors")))
    return net


def verify(root, seed):
    torch.set_num_threads(1)
    curriculum = json.loads(
        (Path(__file__).resolve().parent.parent / "lander/curriculum.json").read_text()
    )["proposal"]
    folder = root / "skills" / f"skills-{seed}"
    components = [
        (restore(folder, name), curriculum[name]) for name in ("steering", "throttle")
    ]
    initial = fuse(model(64, 4), components)
    combined = restore(folder, "combined")
    for x, y in zip(initial.parameters(), combined.parameters(), strict=True):
        torch.testing.assert_close(x, y, atol=0, rtol=0)
    items = envs(16)
    observed = evaluate(initial, items, EVAL_SEEDS)
    recorded = np.load(folder / "scores.npz")
    np.testing.assert_allclose(observed, recorded["eval"][0], atol=1.0e-5)
    for branch in ("skills", "scratch"):
        base = root / branch / f"{branch}-{seed}"
        expected = np.load(base / "scores.npz")["final"]
        actual = evaluate(restore(base, "policy"), items, FINAL_SEEDS[:16])
        np.testing.assert_allclose(actual, expected[:16], atol=1.0e-5)
    extra = evaluate(initial, items, STARTS)
    for item in items:
        item.close()
    return extra


def run(root, workers=12):
    configure()
    seeds = json.loads((root / "skills/run.json").read_text())["seeds"]
    assert set(STARTS).isdisjoint(EVAL_SEEDS + FINAL_SEEDS)
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=min(workers, len(seeds)),
        mp_context=multiprocessing.get_context("fork"),
    ) as pool:
        runs = [pool.submit(verify, root, s) for s in seeds]
        result = np.stack([r.result() for r in runs])
    np.savez_compressed(root / "handoff.npz", data=result, seeds=seeds, starts=STARTS)
    print(
        "Before full PPO, 100 fresh starts per policy", result.mean((0, 1)), flush=True
    )
    print(result.mean(1)[:, [0, 2]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    run(args.root, args.workers)
