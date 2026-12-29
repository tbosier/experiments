"""Can a model learn its next chunk from a compressed copy of the last one?"""

import argparse
import itertools
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from compress import apply_patch, factors
from wiki import (
    BATCH,
    LR,
    WINDOW,
    clock,
    corpus,
    load,
    logits,
    losses,
    printscore,
    restore,
    score,
)

PIECES = 8
HOLD = 32
RANK = 4
ARMS = ("chain", "continuous", "reset", "rolling")


def divide(x):
    """Hold back the last 32 complete windows of each contiguous segment."""
    bounds = (
        np.linspace(0, math.ceil(len(x) / BATCH), PIECES + 1, dtype=int) * BATCH
    ).tolist()
    bounds[-1] = len(x)
    segments = [x[a:b] for a, b in itertools.pairwise(bounds)]
    assert min(map(len, segments)) > HOLD
    return [z[:-HOLD] for z in segments], torch.cat([z[-HOLD:] for z in segments])


@torch.no_grad()
def snapshot(params):
    return {k: v.detach().clone() for k, v in params.items()}


@torch.no_grad()
def encode(params, anchor, dest, rank):
    # Keep CPU work off the model's autograd graph.
    diff = {k: (v - anchor[k]).half().cpu() for k, v in params.items()}

    def pair(item):
        k, v = item
        a, b, _ = factors(v, rank)
        return {k + ".a": a, k + ".b": b}

    with ThreadPoolExecutor(max_workers=4) as pool:
        patch = {k: w for d in pool.map(pair, diff.items()) for k, w in d.items()}
    save_file(patch, dest)
    return sum(v.nbytes for v in patch.values())


def train_chunk(net, params, piece, opt, num, total, *, lr=LR):
    net.train()
    history = []
    for x in piece.split(BATCH):
        rate = min(
            (num + 1) / max(1, 0.05 * total),
            0.55 + 0.45 * math.cos(math.pi * max(0, num / total - 0.05) / 0.95),
        )
        opt.param_groups[0]["lr"] = lr * rate
        opt.zero_grad(set_to_none=True)
        loss = losses(logits(net, x), x).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0)
        opt.step()
        history.append(loss.detach())
        num += 1
    return num, torch.stack(history).cpu().numpy()


def arm_run(arm, out, work, device, net, params, base, chunks, hold, test, total):
    restore(params, base)
    opt = None
    num = 0
    trajectory = [score(net, hold)]
    train_time = []
    pack_time = []
    before = []
    history = []
    bytecounts = []
    for i, part in enumerate(chunks):
        anchor = snapshot(params) if arm == "chain" else base
        tick = clock(device)
        if opt is None or arm != "continuous":
            opt = torch.optim.AdamW(
                params.values(),
                lr=LR,
                betas=(0.9, 0.95),
                weight_decay=0.0,
                fused=device.type == "cuda",
            )
        num, train_loss = train_chunk(net, params, part, opt, num, total)
        train_time.append(clock(device) - tick)
        history.extend(train_loss)
        before.append(score(net, hold))
        if arm in ("chain", "rolling"):
            tick = clock(device)
            name = work / f"{arm}-{i + 1}.safetensors"
            size = encode(params, anchor, name, RANK)
            apply_patch(params, anchor, load_file(name))
            pack_time.append(clock(device) - tick)
            bytecounts.append(size * (i + 1 if arm == "chain" else 1))
            trajectory.append(score(net, hold))
        else:
            trajectory.append(before[-1])
            bytecounts.append(2 * sum(v.numel() for v in params.values()))
            pack_time.append(0.0)
        print(
            arm,
            i + 1,
            "updates",
            num,
            "train",
            round(train_time[-1], 2),
            "compress",
            round(pack_time[-1], 2),
            "held PPL",
            np.exp(trajectory[-1][:, 0].mean()).round(3),
            flush=True,
        )
    assert num == total
    # Reconstruct the entire final model independently from the stored files.
    trained = snapshot(params)
    if arm in ("chain", "rolling"):
        restore(params, base)
        for j in range(1, PIECES + 1) if arm == "chain" else [PIECES]:
            apply_patch(params, params, load_file(work / f"{arm}-{j}.safetensors"))
        assert all(torch.equal(v, trained[k]) for k, v in params.items())
    else:
        # Training uses FP32 master weights. Serve the same FP16 delta format
        # used as the input to compression so storage comparisons are like for like.
        dense = {k: (v - base[k]).half().cpu() for k, v in trained.items()}
        apply_patch(params, base, dense)
    values = score(net, test)
    printscore(arm, values)
    np.savez_compressed(
        out / f"{arm}.npz",
        history=trajectory,
        before=before,
        test=values,
        loss=history,
        training_s=train_time,
        packing_s=pack_time,
        storage=bytecounts,
    )
    ranks = {"continuous": [4, 32], "chain": [4], "reset": [32], "rolling": []}[arm]
    for r in ranks:
        name = work / f"{arm}-post-r{r}.safetensors"
        tick = clock(device)
        size = encode(trained, base, name, r)
        apply_patch(params, base, load_file(name))
        seconds = clock(device) - tick
        value = score(net, test)
        printscore(name.stem, value)
        np.savez_compressed(
            out / f"{name.stem}.npz",
            test=value,
            storage=size,
            packing_s=seconds,
            hold=score(net, hold),
        )


def run(out, work, device):
    torch.set_num_threads(1)
    torch.manual_seed(741)
    out.mkdir(parents=True, exist_ok=False)
    work.mkdir(parents=True, exist_ok=True)
    net, params, tok = load("135M", device)
    base = snapshot(params)
    for p in params.values():
        p.requires_grad_(True)
    x = corpus(tok, "train", device)
    chunks, hold = divide(x)
    total = sum(math.ceil(len(c) / BATCH) for c in chunks)
    test = corpus(tok, "test", device)
    cfg = {
        "model": "135M",
        "chunks": list(map(len, chunks)),
        "hold_per_chunk": HOLD,
        "batch": BATCH,
        "window": WINDOW,
        "updates": total,
        "rank": RANK,
        "lr": LR,
        "arms": ARMS,
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
    }
    print(cfg, flush=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    np.savez_compressed(out / "base.npz", test=score(net, test))
    for arm in ARMS:
        arm_run(arm, out, work, device, net, params, base, chunks, hold, test, total)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    run(args.out, args.work, torch.device(args.device))
