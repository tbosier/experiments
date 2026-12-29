"""Resolve the coarse validation crossings for the three ordinary book runs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from book import book_data
from chain import snapshot, train_chunk
from compress import apply_patch
from wiki import BATCH, LR, clock, load, restore, score


def run(out, work, prior, device):
    torch.set_num_threads(1)
    torch.manual_seed(741)
    net, params, tok = load("135M", device)
    base = snapshot(params)
    train, val, _ = book_data(work / "pg2600.txt", tok, device)
    checks = json.loads((out / "config.json").read_text())["checks"]
    total = checks[-1]
    for p in params.values():
        p.requires_grad_(True)

    def optimizer():
        return torch.optim.AdamW(
            params.values(),
            lr=LR,
            betas=(0.9, 0.95),
            weight_decay=0.0,
            fused=device.type == "cuda",
        )

    # Warm up kernels and AdamW once. Discard these updates.
    train_chunk(net, params, train[: BATCH * 3], optimizer(), 0, total)
    for name in ("base", "roll", "full"):
        if name == "full":
            restore(params, load_file(work / "wiki-full.safetensors"))
        elif name == "roll":
            apply_patch(params, base, load_file(prior / "rolling-8.safetensors"))
        else:
            restore(params, base)
        arm = name + "-full"
        original = np.load(out / f"{arm}.npz")
        steps = np.arange(64, 97)
        times = []
        ppl = []
        tick = clock(device)
        opt = optimizer()
        elapsed = clock(device) - tick
        n = 0
        history = []
        for step in steps:
            tick = clock(device)
            n, loss = train_chunk(
                net, params, train[n * BATCH : step * BATCH], opt, n, total
            )
            elapsed += clock(device) - tick
            times.append(elapsed)
            history.extend(loss)
            value = score(net, val)[:, 0].mean()
            ppl.append(np.exp(value))
            if step in checks:
                reference = original["validation"][checks.index(step), :, 0].mean()
                np.testing.assert_allclose(value, reference, atol=1e-5)
                print(arm, step, round(ppl[-1], 4), flush=True)
        np.testing.assert_allclose(history, original["loss"][:n], atol=1e-5)
        np.savez_compressed(
            out / f"steps-{name}.npz", step=steps, seconds=times, ppl=ppl
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    run(args.out, args.work, args.prior, torch.device(args.device))
