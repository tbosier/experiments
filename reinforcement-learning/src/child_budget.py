"""How much childhood pays back? Time one agent at a time with actual early stops."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import child_agent as ca
from child_world import N, World
from childhood import clock, sequences

SEEDS = tuple(range(801, 813))
LENGTHS = (0, 8, 16, 32, 64, 128)
CONDITIONS = [("scratch", 0)] + [
    (arm, n) for n in LENGTHS for arm in ("carry", "replay")
]
COLS = (
    "updates",
    "actions",
    "checks_actions",
    "qualified",
    "entry",
    "after_ppo",
    "post_sleep",
    "sleep_steps",
    "train_s",
    "check_s",
    "sleep_s",
    "running_retention",
)


def prep(world, base, rules, seed):
    models = {0: (base, 0, 0.0)}
    rng = world.generator(105334 + seed)
    tasks = ca.lesson_tasks(1, world.device)
    start = clock(world.device)
    agent = ca.Learner(base, world)
    for step in range(1, max(LENGTHS) + 1):
        b = tasks.shape[1]
        train = world.draw(tasks, rules, b, rng)
        agent.update(train, torch.rand(10, 1, b, generator=rng, device=world.device))
        if step in LENGTHS:
            w = ca.snapshot(agent.w)
            models[step] = (
                w,
                ca.traces(world, w, agent.count),
                clock(world.device) - start,
            )
    return models


def sequence(world, base, rules, prepared, order, seed, arm, n):
    dev = world.device
    state, bank, _ = prepared[n]
    tasks = torch.tensor(order, device=dev)
    tests = []
    record = []
    for day, task in enumerate(tasks):
        task_id = int(order[day])
        g = world.generator(113568 + seed * 100 + task_id)
        task = task.view(1)
        val = world.draw(
            task, rules, ca.VALID, world.generator(171421 + seed * 100 + task_id), 1
        )
        test = world.draw(
            task, rules, ca.TEST, world.generator(190020 + seed * 100 + task_id), 2
        )
        tests.append(test)
        if arm == "scratch":
            state = base
        opt_s = check_s = sleep_s = 0.0
        train = None
        for k in range(ca.CAP + 1):
            tick = clock(dev)
            score = ca.evaluate(state, world, val)[0].item()
            check_s += clock(dev) - tick
            if k == 0:
                entry = score
            if score >= ca.TARGET or k == ca.CAP:
                break
            tick = clock(dev)
            if train is None:
                train = ca.Learner(state, world)
            trip = world.draw(task, rules, ca.LANES, g)
            train.update(trip, torch.rand(10, 1, ca.LANES, generator=g, device=dev))
            state = train.w
            opt_s += clock(dev) - tick
        state = ca.snapshot(state)
        current = ca.evaluate(state, world, test)[0].item()
        offline = 0
        if arm == "replay" and train is not None:
            tick = clock(dev)
            old = isinstance(bank, torch.Tensor)
            bank = bank + ca.traces(world, state, train.count)
            if old:
                offline = ca.NIGHT
                state = ca.Sleep(state, world, bank).practice(offline)
            sleep_s = clock(dev) - tick
        scores = (
            torch.stack([ca.evaluate(state, world, x)[0] for x in tests]).cpu().numpy()
        )
        h = val.actions().item() // ca.VALID
        record.append(
            [
                k,
                k * ca.LANES * h,
                (k + 1) * ca.VALID * h,
                score >= ca.TARGET,
                entry,
                current,
                scores[-1, 0],
                offline,
                opt_s,
                check_s,
                sleep_s,
                scores.mean(),
            ]
        )
    return record, scores[:, 0]


def run(out, device, seeds):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    world = World(device)
    cfg = {
        "seeds": seeds,
        "conditions": CONDITIONS,
        "columns": COLS,
        "lengths": LENGTHS,
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for i, seed in enumerate(seeds):
        base = ca.initial([seed], device)
        rules = torch.randint(
            2, (1, 2 * N), generator=torch.Generator().manual_seed(371910 + seed)
        ).to(device)
        order = sequences([seed])[0]
        if i == 0:
            warm, count = ca.childhood(world, base, rules, steps=2)
            ca.Sleep(warm, world, ca.traces(world, base, count)).practice(2)
        prepared = prep(world, base, rules, seed)
        records = []
        retention = []
        perm = np.random.default_rng(30004 + seed).permutation(len(CONDITIONS))
        for j in perm:
            a, b = sequence(world, base, rules, prepared, order, seed, *CONDITIONS[j])
            records.append(a)
            retention.append(b)
        index = np.argsort(perm)
        data = np.array(records)[index]
        np.savez_compressed(
            out / f"{seed}.npz",
            order=order,
            record=data,
            retention=np.array(retention)[index],
            prep_s=[prepared[k][2] for _, k in CONDITIONS],
        )
        print(
            "budget",
            seed,
            "actions",
            data[:, :, 1].sum(1).astype(int),
            "retention",
            data[:, -1, -1].round(2),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    run(args.out, torch.device(args.device), args.seeds)
