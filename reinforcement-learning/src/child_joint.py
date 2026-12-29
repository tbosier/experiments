"""Do two practiced skills combine when a single decision needs both answers?"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import child_agent as ca
from child_world import LOGIC, MARKET, World
from childhood import setup

SEEDS = tuple(range(910, 942))
ARMS = ("scratch", "walk", "child", "short")
RULES = ("and", "xor")
STEPS = 64


def pairs(world):
    # Use only price combinations that the isolated market actually generates.
    # Each combination of two truth values has equal sampling weight.
    rng = np.random.default_rng(58104)
    groups = [[] for _ in range(4)]
    for op in (0, 1):
        for a in (0, 1):
            for b in (0, 1):
                permit = (1 - a) | b if op else a & b
                i = world.start[LOGIC] + op * 4 + 2 * a + b
                for p in range(1, 6):
                    for t in range(1, 6):
                        for w in range(max(1, p + t - 3), min(p + t + 2, 11) + 1):
                            j = world.start[MARKET] + ((p - 1) * 5 + t - 1) * 11 + w - 1
                            groups[2 * permit + int(w >= p + t)].append((i, j))
    table = []
    train = []
    test = []
    for g in groups:
        rng.shuffle(g)
        k = len(g) // 4
        test.append(list(range(len(table), len(table) + k)))
        train.append(list(range(len(table) + k, len(table) + len(g))))
        table.extend(g)
    return np.array(table), train, test


def joint(world, operator):
    dev = world.device
    rows, train, test = pairs(world)
    left, right = torch.as_tensor(rows, device=dev).T
    x = world.x[left] + world.x[right]
    mask = world.mask[left]
    labels = torch.zeros(len(rows), dtype=torch.long, device=dev)
    weights = torch.zeros(len(rows), 4, device=dev)
    for k, (fit, held) in enumerate(zip(train, test, strict=True)):
        labels[fit + held] = int(k == 3 if operator == "and" else k in (1, 2))
        weights[held, k] = 1 / len(held)
    return SimpleNamespace(
        x=x,
        mask=mask,
        labels=labels,
        weights=weights,
        device=dev,
        bounds=torch.tensor([len(z) for z in train], device=dev),
        offsets=torch.tensor([z[0] for z in train], device=dev),
    )


def trial(w, task, steps=STEPS):
    n = len(w["w0"])
    dev = task.device
    learner = ca.Learner(w, task)
    g = torch.Generator(device=dev).manual_seed(83534)
    curves = []
    for t in range(steps + 1):
        with torch.no_grad():
            z = ca.logits(learner.w, task)
            matches = (z.argmax(-1) == task.labels).float()
            curves.append(matches @ task.weights)
            if t == steps:
                break
            lp = z.log_softmax(2)
            u = torch.rand((n, 1, ca.LANES // 4, 4), generator=g, device=dev)
            idx = ((u * task.bounds).long() + task.offsets).flatten(2)
            chances = lp[:, :, 0].exp().gather(1, idx.squeeze(1))
            act = (torch.rand(n, ca.LANES, generator=g, device=dev) >= chances).long()[
                :, None, :
            ]
            r = (act == task.labels[idx]).float()
        learner.optimize_rollout(lp, idx, act, r, torch.ones_like(r, dtype=torch.bool))
    return torch.stack(curves, 1).cpu().numpy()


def run(out, device, seeds):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    world = World(device)
    base, rules, _, _ = setup(world, seeds)
    starts = (
        base,
        ca.childhood(world, base, rules, True)[0],
        ca.childhood(world, base, rules)[0],
        ca.childhood(world, base, rules, steps=16)[0],
    )
    table, train, test = pairs(world)
    cfg = {
        "seeds": seeds,
        "arms": ARMS,
        "rules": RULES,
        "steps": STEPS,
        "train": list(map(len, train)),
        "test": list(map(len, test)),
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    result = []
    for rule in RULES:
        task = joint(world, rule)
        curves = np.stack([trial(w, task) for w in starts])
        result.append(curves)
        print(
            rule, curves.mean((1, 3))[:, [0, 1, 4, 8, 16, 32, 64]].round(3), flush=True
        )
    np.savez_compressed(out / "curves.npz", scores=np.stack(result), observations=table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    run(args.out, torch.device(args.device), args.seeds)
