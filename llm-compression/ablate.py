"""Compare removal of each increment and match the optimizer-reset rank-4 control."""

import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from chain import PIECES, RANK, divide, snapshot
from compress import apply_patch
from wiki import clock, corpus, load, printscore, restore, score


def reconstruct(params, base, work, omit=None):
    restore(params, base)
    for i in range(PIECES):
        if i != omit:
            apply_patch(params, params, load_file(work / f"chain-{i + 1}.safetensors"))


def study(out, work, device):
    torch.set_num_threads(1)
    model, p, tok = load("135M", device)
    base = snapshot(p)
    _, hold = divide(corpus(tok, "train", device))
    test = corpus(tok, "test", device)
    # The rank-32 file already contains the ordered top four singular directions.
    tick = clock(device)
    full = load_file(work / "reset-post-r32.safetensors")
    little = {
        k: (v[:, :RANK] if k.endswith(".a") else v[:RANK]).contiguous()
        for k, v in full.items()
    }
    dest = work / "reset-post-r4.safetensors"
    save_file(little, dest)
    apply_patch(p, base, load_file(dest))
    elapsed = (
        clock(device) - tick + np.load(out / "reset-post-r32.npz")["packing_s"].item()
    )
    result = score(model, test)
    printscore("Reset followed by rank 4", result)
    np.savez_compressed(
        out / "reset-post-r4.npz",
        test=result,
        hold=score(model, hold),
        storage=sum(v.nbytes for v in little.values()),
        packing_s=elapsed,
    )
    reconstruct(p, base, work)
    baseline = score(model, hold)
    np.testing.assert_allclose(
        baseline, np.load(out / "chain.npz")["history"][-1], atol=1e-6
    )
    runs = []
    for i in range(PIECES):
        reconstruct(p, base, work, i)
        runs.append(score(model, hold))
    np.savez_compressed(out / "removed.npz", retained=baseline, omitted=runs)
    print(
        "NLL change for each omitted patch",
        np.round(
            (np.stack(runs) - baseline)[:, :, 0].reshape(PIECES, PIECES, -1).mean(2), 4
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    study(args.out, args.work, torch.device(args.device))
