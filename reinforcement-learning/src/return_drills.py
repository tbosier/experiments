"""Score retained controls in the original isolated lessons, in parallel on CUDA."""

import argparse
import ast
import json
import operator
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

import lander_drills as drills
import lander_return as back

LESSONS = ("steering", "throttle")
COUNT = 1024


def compile_reward(spec):
    # Retain the same restricted arithmetic and swap in device operations.
    return drills.arithmetic(
        spec["reward"],
        {
            "abs": (torch.abs, 1),
            "clip": (torch.clamp, 3),
            "min": (
                lambda x, y: torch.minimum(torch.as_tensor(x, device=y.device), y),
                2,
            ),
        },
        {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv,
        },
    )


def starts(p, device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    lo = [-p["x"], p["y_min"], -p["vx"], p["vy_min"], -p["a"], -p["w"]]
    hi = [p["x"], p["y_max"], p["vx"], p["vy_max"], p["a"], p["w"]]
    low = torch.tensor(lo, device=device)
    high = torch.tensor(hi, device=device)
    x = torch.rand(COUNT, 8, device=device, generator=g)
    x[:, :6] = low + (high - low) * x[:, :6]
    contact = x[:, 6] < 0.05
    x[:, 1] = torch.where(contact, 0.001, x[:, 1])
    x[:, 6:] = contact[:, None]
    return x


def step(states, action, name, reward):
    x, y, vx, vy, a, w, l, r = states.unbind(-1)
    firing = (action != 0).float()
    side = torch.zeros_like(x)
    if name == "steering":
        side = (action == 1).float() - (action == 2).float()
        nw = w + 0.04 * side
        na = a + 0.05 * nw
        nvx = vx - 0.037 * a - 0.01 * side
        nx = x + 0.01 * nvx
        nvy = vy
    else:
        nx, nvx, na, nw = x, vx, a, w
        nvy = vy - 0.026 + 0.047 * firing
    ny = y + 0.0225 * nvy
    contact = ny <= 0
    updated = torch.stack((nx, ny, nvx, nvy, na, nw, l, r), -1)
    terms = dict(zip(drills.OBS, states.unbind(-1), strict=True))
    terms.update(
        {
            "n" + k: v
            for k, v in zip(drills.OBS[:6], updated[..., :6].unbind(-1), strict=True)
        }
    )
    terms.update(firing=firing, side=side, contact=contact.float())
    return updated, reward(terms).clamp(-10, 10), contact


def logits(models, x):
    for i in (0, 2, 4):
        x = torch.baddbmm(
            models[f"{i}.bias"][:, None, :], x, models[f"{i}.weight"].transpose(1, 2)
        )
        if i != 4:
            x = x.tanh()
    return x


@torch.no_grad()
def score(actors, spec, name, initial):
    reward = compile_reward(spec)
    policy = {k: torch.stack([a[k] for a in actors]) for k in actors[0]}
    mask = torch.tensor(
        [k in spec["inputs"] for k in drills.OBS], device=initial.device
    )
    actions = [0, 1, 3] if name == "steering" else [0, 2]
    states = initial.expand(len(actors), -1, -1)
    live = torch.ones(states.shape[:2], dtype=torch.bool, device=initial.device)
    returns = torch.zeros_like(live, dtype=torch.float32)
    for _ in range(64):
        chosen = logits(policy, states * mask)[..., actions].argmax(-1)
        states, r, done = step(states, chosen, name, reward)
        returns += live * r
        live &= ~done
    return returns.cpu().numpy()


def run(folder, seeds, device):
    torch.set_num_threads(1)
    lesson = json.loads((back.ROOT / "lander/curriculum.json").read_text())["proposal"]
    path = folder / "drill_starts.safetensors"
    if not path.exists():
        save_file(
            {k: starts(lesson[k], device, 560806 + i) for i, k in enumerate(LESSONS)},
            path,
        )
    tests = load_file(path, device=str(device))
    actors, names = [], []
    for seed in seeds:
        for method in back.PRIOR:
            sub = folder / f"{method}-{seed}"
            data = json.loads((sub / "result.json").read_text())
            progress = (
                data["selected"] if data["selected"] is not None else data["limit"]
            )
            for moves in sorted({0, progress}):
                name = f"{sub.name}/actor-{moves}.safetensors"
                names.append(name)
                actors.append(load_file(folder / name, device=str(device)))
    results = {k: score(actors, lesson[k], k, tests[k]) for k in LESSONS}
    np.savez(folder / "drills.npz", names=names, **results)
    print("Scored", len(names), "policies on", COUNT, "starts in each lesson")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=back.SEEDS)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    run(args.folder, args.seeds, torch.device(args.device))
