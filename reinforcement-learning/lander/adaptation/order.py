"""Same-budget controls for the type and order of earlier practice."""

import argparse
from contextlib import contextmanager
from pathlib import Path

import design as d
import numpy as np
import torch
from inflight import pilot
from practice import FOLDER, dump
from safetensors.torch import load_file
from worlds import SEEDS, VISITS, Exams, World, active, clock, engine

import lander_ppo as ll
from learner import Learner
from sequence import home, parent


@contextmanager
def side():
    normal = engine.SIDE_ENGINE_POWER
    engine.SIDE_ENGINE_POWER = 0.75 * normal
    try:
        yield
    finally:
        engine.SIDE_ENGINE_POWER = normal


def prepare(root, seed, name, learner):
    out = root / str(seed) / "order" / name
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "result.json"
    source = home(seed, False)
    if not dest.exists():
        costs = []
        files = {}
        last = source
        tasks = ("home",) * 3 if name == "repeat" else tuple(reversed(VISITS))
        for i, task in enumerate(tasks):
            # Distinct home starts for each block, paired streams for reversal.
            world = World(seed if name == "reverse" else seed + 10 * (i + 1), task)
            learner.reset(seed, load_file(last, device="cuda"))
            t = clock()
            for n in range(8):
                world.results = []
                batch = learner.pilot.rollout(world)
                learner.update(batch, None, n)
            costs.append(clock() - t)
            world.close()
            last = out / f"actor-{(i + 1) * 8}.safetensors"
            dump(learner.actor, last)
            files[last.name] = d.sha(last)
            if name == "reverse" and i == 0:
                assert d.sha(last) == d.sha(
                    root / str(seed) / "both/direct/actor-8.safetensors"
                )
        d.write(
            dest,
            {
                "training_s": costs,
                "tasks": tasks,
                "hashes": files,
                "source": d.sha(source),
            },
        )
    info = d.read(dest)
    for k, v in info["hashes"].items():
        assert d.sha(out / k) == v
    return out / "actor-24.safetensors"


def run(root, seeds):
    ll.configure()
    assert torch.cuda.is_available()
    learner = Learner(False)
    exams = Exams()
    for seed in seeds:
        dest = root / str(seed) / "order" / "test.json"
        if dest.exists():
            continue
        models = {"home": home(seed, False)}
        for name in ("repeat", "reverse")[:: 1 if seed % 2 else -1]:
            models[name] = prepare(root, seed, name, learner)
        for name in ("series", "mixed", "sleep"):
            models[name] = parent(root, seed, name, 3)
        data = {}
        for task in ("weak", "side"):
            scores = {}
            with active("weak") if task == "weak" else side():
                for name, file in models.items():
                    net = pilot(file)
                    t = clock()
                    observed = exams.score(
                        net, "weak" if task == "weak" else "home", "memory", 32
                    )
                    scores[name] = {
                        "scores": observed.tolist(),
                        "test_s": clock() - t,
                        "hash": d.sha(file),
                    }
            data[task] = scores
            print(
                seed,
                task,
                {k: int(np.array(r["scores"])[:, 2].sum()) for k, r in scores.items()},
                flush=True,
            )
        d.write(dest, data)
    exams.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    cli.add_argument("--root", type=Path, default=FOLDER)
    args = cli.parse_args()
    run(args.root, args.seeds)
