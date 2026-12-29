"""Audit the saved returning agents on identical unseen Drift Relay courses."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

import lander_return as back
import relay_world as rw
from relay_fuse import forward
from relay_sleep import output, tagged
from return_sleep import MODES

COUNT = 512
RADIUS = 0.10
COURSE_SEED = 7195103


def routes(folder, device):
    path = folder / "routes.safetensors"
    if not path.exists():
        generator = torch.Generator(device=device).manual_seed(COURSE_SEED)
        # Same sampling ranges as relay_world.courses, with device-local draws.
        x = (
            torch.rand((COUNT, 2 + 3 * rw.LEGS), generator=generator, device=device) * 2
            - 1
        )
        x[:, 0] *= 0.25
        x[:, 1] *= 0.5
        x[:, 2::3] *= 0.46
        save_file({"routes": x}, path)
    return load_file(path, device=str(device))["routes"]


def stack(models):
    return {k: torch.cat([model[k] for model in models]) for k in models[0]}


@torch.no_grad()
def evaluate(folder, seeds, device):
    trials = routes(folder, device)
    nets = []
    names = []
    for seed in seeds:
        for mode in ("new_only", "replay", *MODES):
            sub = folder / f"{mode}-{seed}"
            record = json.loads((sub / "result.json").read_text())
            for row in record["curve"]:
                if "test" not in row:
                    continue
                names.append(f"{sub.name}/{row['file']}")
                nets.append(load_file(sub / row["file"], device=str(device)))
    combined = stack(nets)
    shared = rw.evaluate(
        lambda obs: output(combined, tagged(obs, True))[..., 4],
        len(nets),
        trials,
        RADIUS,
    )
    # Separate small relay policy is immutable during landing updates.
    tiny = [back.memory("small", seed, device) for seed in seeds]
    for seed, model in zip(seeds, tiny, strict=True):
        assert sum(x.nbytes for x in model.values()) == 412
        name = f"external-{seed}/flight.safetensors"
        if not (folder / name).exists():
            save_file(model, folder / name)
        saved = load_file(folder / name, device=str(device))
        assert all(torch.equal(saved[k], v) for k, v in model.items())
        names.append(name)
    companion = stack(tiny)
    fixed = rw.evaluate(lambda obs: forward(companion, obs), len(seeds), trials, RADIUS)
    return np.array(names), torch.cat([shared, fixed]).cpu().numpy()


def run(folder, seeds, device, verify):
    torch.set_num_threads(1)
    names, scores = evaluate(folder, seeds, device)
    path = folder / "flights.npz"
    if verify:
        with np.load(path) as prev:
            np.testing.assert_array_equal(prev["names"], names)
            np.testing.assert_array_equal(prev["scores"], scores)
    else:
        np.savez(path, names=names, scores=scores, seeds=seeds, radius=RADIUS)
    print(
        "Scored", len(names), "policies on", scores.shape[1], "routes each", flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=back.SEEDS)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    run(args.folder, args.seeds, torch.device(args.device), args.verify)
