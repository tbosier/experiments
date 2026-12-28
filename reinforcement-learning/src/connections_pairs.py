"""Does picking each specialist by its original lesson predict a good pairing?"""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch

from connections import ROOT, SEEDS, archived
from connections_probe import original_task
from lander_drills import fuse
from lander_ppo import configure, envs, evaluate, model
from lander_verify import restore

STARTS = list(range(1629000, 1629032))


def combine(s, t):
    plan = json.loads((ROOT / "lander/curriculum.json").read_text())["proposal"]
    actors = [
        (restore(ROOT / f"lander/skills/skills-{seed}", name), plan[name])
        for name, seed in (("steering", s), ("throttle", t))
    ]
    return fuse(model(64, 4), actors)


def score(s, t):
    torch.set_num_threads(1)
    agent = combine(s, t)
    worlds = envs(len(STARTS))
    result = evaluate(agent, worlds, STARTS)
    for w in worlds:
        w.close()
    return result


def run(out, workers):
    configure()
    grades = []
    for seed in SEEDS:
        agent = archived(seed, "combined")
        grades.append(
            [
                original_task(agent, agent, 3322, name)[0].mean()
                for name in ("steering", "throttle")
            ]
        )
    grades = np.array(grades)
    choice = grades.argmax(0)
    print("Best original drills, by seed", np.array(SEEDS)[choice], flush=True)
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        jobs = [pool.submit(score, s, t) for s, t in product(SEEDS, repeat=2)]
        result = np.array([j.result() for j in jobs]).reshape(
            len(SEEDS), len(SEEDS), len(STARTS), 3
        )
    np.savez_compressed(
        out / "pairs.npz",
        seeds=SEEDS,
        starts=STARTS,
        grades=grades,
        choice=choice,
        scores=result,
    )
    print(
        "Selected vs average",
        result[tuple(choice)].mean(0),
        result.mean((0, 1, 2)),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    run(args.out, args.workers)
