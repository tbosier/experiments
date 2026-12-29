"""Fresh orders and agents after the budget sweep, with at least one update per town."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

import child_agent as ca
from child_world import N, World
from childhood import COLUMNS, Suite, sequence, setup

SEEDS = tuple(range(1001, 1025))
METHODS = ("scratch", "continuous", "walk", "child", "replay")
SHORT = 16


def run(out, device, seeds):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    world = World(device)
    base, rules, order, rep = setup(world, seeds)
    suite = Suite(world, rules[rep])
    walk, _ = ca.childhood(world, base, rules, True, SHORT)
    child, counts = ca.childhood(world, base, rules, False, SHORT)
    targets = ca.traces(world, child, counts)[rep]
    starts = {
        k: ca.select(v, rep)
        for k, v in {"base": base, "child": child, "walk": walk}.items()
    }
    cfg = {
        "seeds": seeds,
        "methods": METHODS,
        "prep": SHORT,
        "minimum": 1,
        "columns": COLUMNS,
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    np.savez_compressed(
        out / "schedule.npz", order=order.cpu().numpy(), rules=rules.cpu().numpy()
    )
    for name in METHODS:
        path = out / "integrated.safetensors" if name == "replay" else None
        data = sequence(
            suite, order, name, starts, targets, True, minimum=1, export=path
        )
        if path:
            shared = load_file(path, device=str(device))
            result = suite.retention(ca.select(shared, rep), order).cpu().numpy()
            # The file has one row per seed (rotation 0). Verify its end scores
            # against exactly those rows of the recorded history.
            np.testing.assert_allclose(
                result[::N], data["retention"][::N, -1], atol=1e-6
            )
        np.savez_compressed(out / f"{name}.npz", **data)
        r = data["summary"]
        print(
            name,
            "actions",
            round(float(r[:, :, 2].sum(1).mean())),
            "test",
            r[:, :, 6].mean().round(4),
            "retained",
            r[:, -1, 8].mean().round(4),
            "steps",
            r[:, :, 1].mean(0).round(2),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()
    run(args.out, torch.device(args.device), args.seeds)
