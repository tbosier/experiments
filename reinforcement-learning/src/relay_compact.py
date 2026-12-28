"""Can a separate flight policy also fit within the shared model's added bytes?"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from relay_fuse import forward, fresh, stack
from relay_sleep import (
    FLIGHT_TEST_SEED,
    N_TEST,
    STEPS,
    dream,
    pulse_loss,
    raw_size,
    teachers,
    trainable,
)
from relay_world import RADIUS, courses, evaluate


def run(root, device):
    torch.set_num_threads(1)
    for folder in (root, root / "precision"):
        radius = json.loads((folder / "run.json").read_text()).get("radius", RADIUS)
        _, flight, seeds, shape = teachers(folder, device)
        n = len(seeds)
        gen = torch.Generator(device=device).manual_seed(627041)
        net = trainable(stack([fresh(seed, (6, 6)) for seed in seeds], device))
        opt = torch.optim.Adam(net.values(), lr=0.002, fused=device.type == "cuda")
        for i in range(STEPS):
            x, _ = dream(n, gen, device)
            target = forward(flight, x, shape)
            loss = pulse_loss(forward(net, x), target).mean(1).sum()
            opt.param_groups[0]["lr"] = 0.002 * (1 - 0.92 * i / STEPS)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        trials = courses(N_TEST, FLIGHT_TEST_SEED, device)

        def threshold(x):
            return (
                x[..., 4]
                + 0.0375 * x[..., 3]
                + 0.01 * x[..., 6]
                - 0.05 * x[..., 1]
                - 0.1
            )

        scores = (
            evaluate(lambda x, net=net: forward(net, x), n, trials, radius)
            .cpu()
            .numpy()
        )
        rule = evaluate(threshold, 1, trials, radius).cpu().numpy()
        out = folder / "sleep"
        np.savez_compressed(
            out / "small.npz", captures=scores, rule=rule, raw_bytes=raw_size(net)
        )
        save_file(net, out / "small.safetensors")
        print(
            folder,
            raw_size(net),
            scores.mean(),
            (scores == 12).mean(),
            rule.mean(),
            (rule == 12).mean(),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    run(args.root, torch.device(args.device))
