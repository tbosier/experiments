"""Make truncated SVD patches and test them after reading them back from disk."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from wiki import corpus, load, printscore, restore, score


def factors(matrix, rank):
    """Use the smaller Gram matrix in float64. Store balanced factors in FP16."""
    w = matrix.detach().cpu().double()
    if not 1 <= rank <= min(w.shape):
        raise ValueError(rank)
    transpose = w.shape[0] < w.shape[1]
    if transpose:
        w = w.T
    vals, vec = torch.linalg.eigh(w.T @ w)
    v = vec[:, -rank:].flip(1)
    energy = vals.clamp_min(0).flip(0)
    root = energy[:rank].pow(0.25)
    a = (w @ v) / root.clamp_min(1e-25)
    b = (v * root).T
    if transpose:
        a, b = b.T, a.T
    return a.half().contiguous(), b.half().contiguous(), energy


def factor_all(weights, ranks, folder, tag, out):
    tick = time.perf_counter()
    stats = []
    pieces = {}
    for k, x in weights.items():
        a, b, energy = factors(x, max(ranks))
        pieces[k] = (a, b)
        stats.append([float(energy.sum()), *[float(energy[:r].sum()) for r in ranks]])
    elapsed = time.perf_counter() - tick
    sizes = {}
    for r in ranks:
        pack = {}
        for k, (a, b) in pieces.items():
            pack[k + ".a"] = a[:, :r].contiguous()
            pack[k + ".b"] = b[:r].contiguous()
        dest = folder / f"{tag}-r{r}.safetensors"
        save_file(pack, dest)
        sizes[r] = [sum(p.nbytes for p in pack.values()), dest.stat().st_size]
    np.savez_compressed(
        out / f"spectrum-{tag}.npz",
        keys=list(weights),
        energy=stats,
        seconds=elapsed,
        sizes=list(sizes.values()),
        ranks=ranks,
    )
    print(
        "SVD",
        tag,
        round(elapsed, 2),
        "s",
        np.round(np.sum(stats, axis=0) / np.sum(stats, axis=0)[0], 4),
        flush=True,
    )


@torch.no_grad()
def apply_patch(params, base, weights, replace=False, scramble=False):
    """Always rebuild from the original weights. Never accumulate two patches."""
    rng = torch.Generator().manual_seed(51773)
    for k, p in params.items():
        if k in weights:
            delta = weights[k].to(p)
        else:
            a, b = weights[k + ".a"], weights[k + ".b"]
            if scramble:
                # Keep size, rank and singular values. Break association with neurons.
                a = a[torch.randperm(a.size(0), generator=rng)]
                b = b[:, torch.randperm(b.size(1), generator=rng)]
            delta = a.to(p) @ b.to(p)
        p.copy_(delta if replace else base[k] + delta)


def evaluate(out, work, device):
    cfg = json.loads((out / "config.json").read_text())
    model, p, tok = load(cfg["size"], device)
    base = {k: v.detach().clone() for k, v in p.items()}
    x = corpus(tok, "test", device)
    base_score = score(model, x)
    printscore("test base", base_score)
    np.savez_compressed(out / "test-base.npz", scores=base_score)

    def check(tag, methods):
        names = []
        values = []
        for name, filename, replace, scramble in methods:
            w = load_file(work / filename)
            apply_patch(p, base, w, replace, scramble)
            s = score(model, x)
            if not np.isfinite(s).all():
                raise ValueError(name)
            names.append(name)
            values.append(s)
            printscore(f"test {tag} {name}", s)
        np.savez_compressed(out / f"test-{tag}.npz", methods=names, scores=values)

    for seed in cfg["seeds"]:
        methods = [("dense", f"dense-{seed}.safetensors", False, False)]
        methods.extend(
            (f"r{r}", f"{seed}-r{r}.safetensors", False, False) for r in cfg["ranks"]
        )
        methods.append(("permuted4", f"{seed}-r4.safetensors", False, True))
        check(str(seed), methods)
    check(
        "absolute",
        [(f"r{r}", f"base-r{r}.safetensors", True, False) for r in (16, 64, 128)],
    )
    restore(p, base)
    assert all(torch.equal(q, base[k]) for k, q in p.items())
    np.testing.assert_allclose(score(model, x[:16]), base_score[:16], atol=1e-6)


def run(out, work, device, stage):
    cfg = json.loads((out / "config.json").read_text())
    if stage != "test":
        for seed in cfg["seeds"]:
            weights = load_file(work / f"dense-{seed}.safetensors")
            factor_all(weights, cfg["ranks"], work, str(seed), out)
        net, params, _ = load(cfg["size"], torch.device("cpu"))
        factor_all(params, [16, 64, 128], work, "base", out)
        del net, params
    if stage != "factor":
        evaluate(out, work, device)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--stage", choices=["all", "test", "factor"], default="all")
    args = p.parse_args()
    run(args.out, args.work, torch.device(args.device), args.stage)
