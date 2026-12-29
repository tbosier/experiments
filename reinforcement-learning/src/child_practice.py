"""How do repeated attempts and the amount and timing of replay affect two skills?"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

import child_agent as ca
from child_world import World
from childhood import Suite, clock, rotate, select_trip, setup

SEEDS = tuple(range(701, 725))
BOUTS = 16
DOSES = (*range(65), 96, 128)
# For each of the 16 waking sessions, do one PPO update and then this many
# offline steps. Late uses the same total as four per night, all at the end.
CONDITIONS = (
    "continuous",
    "practice",
    "replay1",
    "replay4",
    "replay16",
    "replay64",
    "late",
    "copy4",
    "copy16",
    "copy64",
)
STARTS = ("alone", "prior", "lessons")


def schedule(name, index):
    if name == "late":
        return BOUTS * 4 if index + 1 == BOUTS else 0
    if name.startswith("replay"):
        return int(name[6:])
    if name.startswith("copy"):
        return int(name[4:])
    return 0


def study(suite, order, start, prior):
    world = suite.world
    x, y = map(rotate, order[:, :2].T)
    tests = [select_trip(suite.test, i) for i in (x, y)]

    def score(weights):
        return torch.stack([ca.evaluate(weights, world, t)[0] for t in tests], 1)

    if prior:
        agent = ca.Learner(start, world)
        rng = world.generator(887023)
        for _ in range(ca.CAP):
            agent.update(*suite.training(rng, x))
        start = ca.snapshot(agent.w)
        old = ca.traces(world, start, agent.count)
    else:
        old = 0
    first = score(start)
    before = []
    after = []
    secs = []
    for name in CONDITIONS:
        if not prior and (name.startswith("replay") or name == "late"):
            # Imitating the very same current policy with no older teacher is
            # already at the optimum. Avoid optimizing floating-point noise.
            before.append(torch.full_like(before[0], float("nan")))
            after.append(torch.full_like(after[0], float("nan")))
            secs.append([0.0, 0.0])
            continue
        # A new optimizer for every practice session controls for the reset at sleep.
        # Continuous keeps Adam through all 16 updates as a separate reference.
        rng = world.generator(119156)
        now = start
        counts = 0
        awake = []
        asleep = []
        totals = [0.0, 0.0]
        for i in range(BOUTS):
            tick = clock(world.device)
            if i == 0 or name != "continuous":
                learner = ca.Learner(now, world)
            learner.update(*suite.training(rng, y))
            active = ca.snapshot(learner.w)
            counts = learner.count if name == "continuous" else counts + learner.count
            totals[0] += clock(world.device) - tick
            awake.append(score(active))
            n = schedule(name, i)
            if n:
                tick = clock(world.device)
                # 'copy' starts from yesterday's long-term student, so the only
                # route for today's learning into that student is imitation.
                student = now if name.startswith("copy") else active
                target = old + ca.traces(world, active, counts)
                now = ca.Sleep(student, world, target).practice(n)
                totals[1] += clock(world.device) - tick
            else:
                now = active
            asleep.append(score(now))
        before.append(torch.stack(awake, 1))
        after.append(torch.stack(asleep, 1))
        secs.append(totals)
        if name == "continuous":
            # Different question. Freeze both teachers and measure how much
            # imitation an old student needs with no further environment access.
            frozen = ca.Sleep(start, world, old + ca.traces(world, active, counts))
            dose = [first]
            for earlier, later in itertools.pairwise(DOSES):
                dose.append(score(frozen.practice(later - earlier)))
    return {
        "initial": first.cpu().numpy(),
        "before": torch.stack(before).cpu().numpy(),
        "after": torch.stack(after).cpu().numpy(),
        "dose": torch.stack(dose, 1).cpu().numpy(),
        "seconds": secs,
        "actions_y": (tests[1].actions() // ca.TEST * ca.LANES).cpu().numpy(),
        "actions_x": (tests[0].actions() // ca.TEST * ca.LANES * ca.CAP * int(prior))
        .cpu()
        .numpy(),
        "order": order[:, :2].cpu().numpy(),
    }


def run(out, device, seeds):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    world = World(device)
    base, rules, order, rep = setup(world, seeds)
    suite = Suite(world, rules[rep])
    child, _ = ca.childhood(world, base, rules)
    cfg = {
        "seeds": seeds,
        "conditions": CONDITIONS,
        "doses": DOSES,
        "bouts": BOUTS,
        "starts": STARTS,
        "x_updates": ca.CAP,
        "goal": ca.TARGET,
        "test": ca.TEST,
        "lanes": ca.LANES,
        "epochs": ca.EPOCHS,
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for name in STARTS:
        weights = ca.select(child if name == "lessons" else base, rep)
        data = study(suite, order, weights, name != "alone")
        np.savez_compressed(out / f"{name}.npz", **data)
        print(
            name,
            "start",
            data["initial"].mean(0).round(3),
            "dose",
            data["dose"].mean(0)[[0, 4, 8, 16, 32, 64, -1]].round(3),
            flush=True,
        )
        print("final", data["after"][:, :, -1].mean(1).round(3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = p.parse_args()
    run(args.out, torch.device(args.device), args.seeds)
