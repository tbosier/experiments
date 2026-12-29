"""Train each adaptation arm from a specified inherited policy or random start."""

import argparse
from pathlib import Path

import design as d
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from worlds import BLOCK, GPU, SEEDS, VISITS, Exams, World, active, clock

import lander_ppo as ll
from learner import Learner

FOLDER = Path("runs/main")
PLAIN = "scratch"
CAUSAL = "scratch_effect"


def dump(net, path):
    v = net.state_dict()
    assert all(torch.isfinite(t).all() for t in v.values())
    save_file(v, path)
    w = load_file(path, device="cuda")
    assert all(torch.equal(x, w[k]) for k, x in v.items())


def train(root, learner, exams, task, seed, arm, source=None, sleep=None, limit=None):
    out = root / str(seed) / task / arm
    out.mkdir(exist_ok=True, parents=True)
    dest = out / "result.json"
    if limit is None:
        limit = 96 if task == "weak" else 8
    source_sha = d.sha(source) if source else None
    if dest.exists():
        rec = d.read(dest)
        assert (
            rec["source"] == source_sha
            and rec["limit"] == limit
            and rec["adjusted"] == learner.adjusted
        )
        for k, v in rec["hashes"].items():
            assert d.sha(out / k) == v
        return out
    t = clock()
    learner.reset(seed, load_file(source, device="cuda") if source else None)
    actor = learner.actor
    world = World(seed, task)
    setup_s = clock() - t
    selected = None
    curve = []
    tests = {}
    costs = {k: 0.0 for k in ("ppo", "rollout", "sleep", "val", "test")}
    fits = []
    stages = []
    for n in range(limit + 1):
        if n % 4 == 0 and (n <= 16 or n % 8 == 0):
            t = clock()
            v = exams.score(actor, task, "val", 20)
            costs["val"] += clock() - t
            passed = int(v[:, 2].sum()) >= 16
            if selected is None and passed:
                selected = n
            row = {
                "updates": n,
                "pass": passed,
                "val": v.tolist(),
                "cost": costs.copy(),
            }
            curve.append(row)
            if n in (0, 4, 8, selected, limit):
                dump(actor, out / f"actor-{n}.safetensors")
            if n in (0, 8, selected, limit):
                t = clock()
                test = exams.score(actor, task, "test", 32)
                costs["test"] += clock() - t
                tests[str(n)] = test.tolist()
            if n >= 8 and (selected is not None or n == limit):
                break
        t = clock()
        world.results = []
        batch = learner.pilot.rollout(world)
        after = (
            torch.as_tensor(np.concatenate(world.results), device=GPU)
            if learner.adjusted
            else None
        )
        costs["rollout"] += clock() - t
        estimate = learner.update(batch, after, n)
        costs["ppo"] += clock() - t
        if estimate is not None:
            fits.append(estimate)
        if sleep and n + 1 in (4, 8):
            history = sleep(learner, batch[0], n + 1, out, task, seed, exams)
            costs["sleep"] += history["seconds"]
            stages.append(history)
    world.close()
    if fits:
        values = torch.stack(fits).contiguous()
        assert torch.isfinite(values).all()
        save_file({"effects": values}, out / "engine.safetensors")
    files = {p.name: d.sha(p) for p in sorted(out.glob("*.safetensors"))}
    d.write(
        dest,
        {
            "arm": arm,
            "task": task,
            "seed": seed,
            "limit": limit,
            "adjusted": learner.adjusted,
            "source": source_sha,
            "setup_s": setup_s,
            "selected": selected,
            "curve": curve,
            "tests": tests,
            "cost": costs,
            "stages": stages,
            "hashes": files,
        },
    )
    print(
        seed,
        task,
        arm,
        "first",
        selected,
        "training",
        round(costs["ppo"] + costs["sleep"], 2),
        "landed",
        {k: int(np.array(v)[:, 2].sum()) for k, v in tests.items()},
        flush=True,
    )
    return out


def initialize(root):
    import Box2D
    import gymnasium

    ll.configure()
    assert torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 7
    root.mkdir(exist_ok=True, parents=True)
    path = root / "env.json"
    meta = {
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "box2d": Box2D.__version__,
        "gym": gymnasium.__version__,
        "batch": BLOCK,
    }
    if path.exists():
        assert d.read(path) == meta
    else:
        d.write(path, meta)
    t = clock()
    learners = {k: Learner(k) for k in (False, True)}
    print(meta, "graph setup", round(clock() - t, 3), flush=True)
    return learners, Exams()


def baseline(root, seeds, tasks):
    learners, exams = initialize(root)
    for seed in seeds:
        for task in tasks:
            with active(task):
                for adj in (False, True)[:: 1 if seed % 2 else -1]:
                    train(
                        root, learners[adj], exams, task, seed, CAUSAL if adj else PLAIN
                    )
    exams.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument(
        "--tasks", nargs="+", choices=(*VISITS, "weak"), default=("weak", *VISITS)
    )
    parser.add_argument("--root", type=Path, default=FOLDER)
    args = parser.parse_args()
    baseline(args.root, args.seeds, args.tasks)
