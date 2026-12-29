"""Recreate the full-precision, continuous WikiText starting point for a second task."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from chain import arm_run, divide, snapshot, train_chunk
from wiki import BATCH, LR, clock, corpus, load, printscore, score


def save_sources(work, stream):
    full = np.load(work / "wiki-full.npz")
    roll = np.load(stream / "rolling.npz")
    assert len(full["loss"]) == len(roll["loss"])
    np.savez_compressed(
        work / "sources.npz",
        full_loss=full["loss"],
        full_s=full["seconds"],
        roll_loss=roll["loss"],
        roll_s=roll["training_s"].sum() + roll["packing_s"].sum(),
    )


def run(work, prior, device, stream=None):
    work.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(741)
    model, params, tok = load("135M", device)
    for p in params.values():
        p.requires_grad_(True)
    parts, hold = divide(corpus(tok, "train", device))
    total = sum(math.ceil(len(b) / BATCH) for b in parts)
    base = snapshot(params)
    opt = torch.optim.AdamW(
        params.values(),
        lr=LR,
        betas=(0.9, 0.95),
        weight_decay=0.0,
        fused=device.type == "cuda",
    )
    start = clock(device)
    n = 0
    histories = []
    for part in parts:
        n, h = train_chunk(model, params, part, opt, n, total)
        histories.extend(h)
        print("WikiText step", n, flush=True)
    elapsed = clock(device) - start
    test = score(model, corpus(tok, "test", device))
    printscore("continuous FP32 source", test)
    save_file(
        {k: p.detach().cpu() for k, p in params.items()}, work / "wiki-full.safetensors"
    )
    np.savez_compressed(
        work / "wiki-full.npz", loss=histories, seconds=elapsed, test=test
    )
    if stream is None:
        # Standalone book run. Only train the one compressed WikiText source.
        stream = work
        prior.mkdir(parents=True, exist_ok=True)
        del opt
        arm_run(
            "rolling",
            stream,
            prior,
            device,
            model,
            params,
            base,
            parts,
            hold,
            corpus(tok, "test", device),
            total,
        )
    save_sources(work, stream)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("--stream", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = p.parse_args()
    run(args.work, args.prior, torch.device(args.device), args.stream)
