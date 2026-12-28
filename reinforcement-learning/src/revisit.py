"""Test whether preserved old navigation also changes learning on a *new* maze."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file

from analyze import crossing
from learner import concatenate, sync, train_maze
from locks import NewPlain


def run(root, device):
    if device.type == "cpu":
        torch.set_num_threads(4)
    start = sync(device)
    meta = json.loads((root / "navigation" / "run.json").read_text())
    info = json.loads((root / "rehearsal" / "run.json").read_text())
    cfg = SimpleNamespace(**meta["cfg"])
    cfg.steps = meta["plain_steps"]
    cfg.decay_steps = 400
    n = meta["seeds"]
    old = load_file(root / "curricula.safetensors", device=str(device))
    prior = {key: val[0] for key, val in old.items()}
    bank = load_file(root / "rehearsal" / "policies.safetensors", device=str(device))
    state = concatenate(prior, {key: val.flatten(0, 1) for key, val in bank.items()})
    maze = NewPlain(range(n), device)
    count = len(info["methods"]) + 1
    _, curve, _ = train_maze(state, maze, cfg, 97, count)
    curve = curve.reshape(count, n, -1)
    times, hits = crossing(curve)
    interactions = times * cfg.interval * cfg.batch
    print(
        "Confirmation means",
        interactions[:, n // 2 :].mean(1),
        "hits",
        hits[:, n // 2 :].sum(1),
    )
    np.savez_compressed(
        root / "rehearsal" / "plain.npz",
        curve=curve,
        interactions=interactions,
        hit=hits,
        methods=["prior", *info["methods"]],
        seconds=sync(device) - start,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = p.parse_args()
    run(args.root, torch.device(args.device))
