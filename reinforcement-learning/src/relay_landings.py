"""Run untouched and consolidated pilots on paired fresh Box2D starts."""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from lander_ppo import configure, envs, evaluate, model
from relay_fuse import read_plan, source
from relay_sleep import output, tagged

STARTS = list(range(9286730, 9286830))


def combined(net):
    def actor(x):
        return output(net, tagged(x[None], False))[0, :, :4]

    return actor


def worker(folder, index, seed):
    torch.set_num_threads(1)
    plan = read_plan(folder / "wiring.json")
    old = source(plan["full"]["skill"], seed, True)
    baseline = model(64, 4)
    for j, (w, b) in enumerate(old):
        baseline[2 * j].load_state_dict({"weight": w, "bias": b})
    policies = [baseline]
    for name in ("new_only", "replay"):
        batch = load_file(folder / f"sleep/{name}.safetensors")
        policies.append(combined({k: v[index : index + 1] for k, v in batch.items()}))
    env = envs(20)
    runs = [evaluate(pi, env, STARTS) for pi in policies]
    for e in env:
        e.close()
    print(seed, "return", np.stack(runs).mean(1)[:, 0].round(1), flush=True)
    return runs


def run(folder, workers):
    configure()
    seeds = json.loads((folder / "sleep/run.json").read_text())["seeds"]
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        jobs = [pool.submit(worker, folder, i, s) for i, s in enumerate(seeds)]
        result = np.stack([job.result() for job in jobs], axis=1)
    np.savez_compressed(
        folder / "sleep/landings.npz", data=result, seeds=seeds, starts=STARTS
    )
    print("Average return, length and landing rate", result.mean((1, 2)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    run(args.folder, args.workers)
