"""Compress the learned cross-connections into removable low-rank updates."""

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from connections import ROOT, SEEDS, SLICES, STARTS, archived
from connections_probe import collected, original_task
from lander_ppo import configure, envs, evaluate, model

RANKS = (1, 4)


def compress(cross, rank):
    if not 1 <= rank <= 32:
        raise ValueError(rank)
    factors = {}
    for i, sl in enumerate(SLICES):
        u, s, v = torch.linalg.svd(
            cross[2].weight.detach()[sl].double(), full_matrices=False
        )
        factors[f"out{i}"] = (u[:, :rank] * s[:rank]).float().contiguous()
        factors[f"in{i}"] = v[:rank].float().contiguous()
    return factors


@torch.no_grad()
def attach(base, factors):
    for i, sl in enumerate(SLICES):
        base[2].weight[sl].copy_(factors[f"out{i}"] @ factors[f"in{i}"])
    return base


def worker(out, seed):
    torch.set_num_threads(1)
    scratch = model(64, 4)
    scratch.load_state_dict(
        load_file(ROOT / f"lander/scratch/scratch-{seed}/policy.safetensors")
    )
    cross = collected(out, seed, "cross")
    ref = archived(seed, "combined")
    trials = envs(20)
    result = [evaluate(scratch, trials, STARTS)]
    drills = []
    for r in RANKS:
        path = out / f"rank{r}-{seed}.safetensors"
        save_file(compress(cross, r), path)
        actor = attach(archived(seed, "combined"), load_file(path))
        result.append(evaluate(actor, trials, STARTS))
        drills.append(
            [original_task(actor, ref, seed, t)[0] for t in ("steering", "throttle")]
        )
        # Dropping the patch restores every parameter of the handoff.
        with torch.no_grad():
            for sl in SLICES:
                actor[2].weight[sl].zero_()
            for p, q in zip(actor.parameters(), ref.parameters(), strict=True):
                assert torch.equal(p, q)
    for e in trials:
        e.close()
    return result, drills


def run(out, workers):
    configure()
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        jobs = [pool.submit(worker, out, s) for s in SEEDS]
        result = [j.result() for j in jobs]
    scores = np.array([a for a, _ in result])
    drills = np.array([b for _, b in result])
    np.savez_compressed(out / "extra.npz", scores=scores, drills=drills, ranks=RANKS)
    print(
        "Scratch, rank 1 and rank 4", scores.mean((0, 2)), "drills", drills.mean((0, 3))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    run(args.out, args.workers)
