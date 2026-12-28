"""Check retention on a fresh set of Box2D starts after each length of sleep."""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from connections import archived
from lander_ppo import ROOT, configure, envs, evaluate, model
from relay_landings import combined

STARTS = list(range(1583000, 1583100))


def check(out, seed, stages, snapshots):
    torch.set_num_threads(1)
    scratch = model(64, 4)
    scratch.load_state_dict(
        load_file(ROOT / f"lander/scratch/scratch-{seed}/policy.safetensors")
    )
    worlds = envs(20)
    original = evaluate(archived(seed, "policy"), worlds, STARTS)
    fresh = evaluate(scratch, worlds, STARTS)
    data = []
    for stage in stages:
        policies = load_file(out / f"{stage}-{seed}.safetensors")
        data.append(
            [
                evaluate(
                    combined({k: v[i : i + 1] for k, v in policies.items()}),
                    worlds,
                    STARTS,
                )
                for i in range(len(snapshots))
            ]
        )
    for w in worlds:
        w.close()
    return original, fresh, data


def run(out, workers):
    configure()
    meta = json.loads((out / "protocol.json").read_text())
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        jobs = [
            pool.submit(check, out, s, meta["stages"], meta["snapshots"])
            for s in meta["seeds"]
        ]
        results = [j.result() for j in jobs]
    original, fresh, sleep = map(np.array, zip(*results, strict=True))
    np.savez_compressed(
        out / "landings.npz",
        original=original,
        scratch=fresh,
        sleep=sleep,
        starts=STARTS,
        seeds=meta["seeds"],
    )
    print("Original pilot and scratch", original.mean((0, 1)), fresh.mean((0, 1)))
    print("Shared pilot", sleep.mean((0, 3)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    run(args.out, args.workers)
