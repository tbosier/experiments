"""Additional tests on unrelated Python text and a directly learned rank-4 adapter."""

import argparse
import hashlib
import json
import sys
import sysconfig
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from compress import apply_patch
from wiki import WINDOW, corpus, fit, load, printscore, restore, score

RANK = 4
FILES = ["typing.py", "statistics.py", "functools.py", "pprint.py"]


class LowRank(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.down = nn.Parameter(layer.weight.new_empty(RANK, layer.in_features))
        nn.init.kaiming_uniform_(self.down, a=5**0.5)
        self.up = nn.Parameter(layer.weight.new_zeros(layer.out_features, RANK))

    def forward(self, x):
        return self.layer(x) + 2 * F.linear(F.linear(x, self.down), self.up)


@torch.no_grad()
def attach(net, params, initial=None):
    """Use the same rank and scale for a new patch or a stored pair of factors."""
    torch.manual_seed(592)
    updates = {}
    for name in params:
        key = name.removesuffix(".weight")
        wrapper = LowRank(net.get_submodule(key))
        if initial is not None:
            wrapper.up.copy_(initial[name + ".a"].to(wrapper.up) * 0.5)
            wrapper.down.copy_(initial[name + ".b"])
        net.set_submodule(key, wrapper)
        updates[name + ".a"] = wrapper.up
        updates[name + ".b"] = wrapper.down
    return updates


@torch.no_grad()
def fold(net, params, updates, base, dest):
    patch = {
        k: (p * (2 if k.endswith(".a") else 1)).half().cpu() for k, p in updates.items()
    }
    for name in params:
        key = name.removesuffix(".weight")
        net.set_submodule(key, net.get_submodule(key).layer)
    save_file(patch, dest)
    apply_patch(params, base, load_file(dest))
    return sum(v.nbytes for v in patch.values())


def direct(out, work, device, stream=False):
    net, params, tok = load("135M", device)
    base = {k: p.detach().clone() for k, p in params.items()}
    x = corpus(tok, "train", device)
    if stream:
        from chain import divide

        parts, _ = divide(x)
        x = torch.cat(parts)
    updates = attach(net, params)
    history, elapsed = fit(net, x, updates, None if stream else 73, 2e-4)
    size = fold(net, params, updates, base, work / "direct-r4.safetensors")
    test = score(net, corpus(tok, "test", device))
    if stream:
        printscore("Stream direct", test)
        np.savez_compressed(
            out / "direct.npz",
            test=test,
            loss=history,
            training_s=elapsed,
            packing_s=0.0,
            storage=size,
        )
        return
    validation = score(net, corpus(tok, "validation", device))
    printscore("Direct training", test)
    np.savez_compressed(
        out / "direct.npz",
        loss=history,
        seconds=elapsed,
        scores=test,
        validation=validation,
        bytes=size,
    )


def other(out, work, device):
    cfg = json.loads((out / "config.json").read_text())
    net, p, tok = load(cfg["size"], device)
    base = {k: v.detach().clone() for k, v in p.items()}
    stdlib = Path(sysconfig.get_path("stdlib"))
    text = "\n\n".join((stdlib / f).read_text() for f in FILES)
    ids = tok.encode(text, add_special_tokens=False).ids
    x = torch.tensor(ids[: len(ids) // WINDOW * WINDOW], device=device).view(-1, WINDOW)
    results = {"base": score(net, x)}
    for seed in cfg["seeds"]:
        for tag in ["dense", "r1", "r4", "r16", "r64", "r128"]:
            name = f"dense-{seed}" if tag == "dense" else f"{seed}-{tag}"
            apply_patch(p, base, load_file(work / f"{name}.safetensors"))
            results[name] = score(net, x)
    if cfg["size"] == "135M":
        apply_patch(p, base, load_file(work / "direct-r4.safetensors"))
        results["direct"] = score(net, x)
    restore(p, base)
    np.testing.assert_allclose(score(net, x[:16]), results["base"][:16], atol=1e-6)
    for name, sc in results.items():
        printscore(name, sc)
    np.savez_compressed(
        out / "python.npz",
        files=FILES,
        sha256=hashlib.sha256(text.encode()).hexdigest(),
        version=sys.version.split()[0],
        **results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument(
        "--stage", choices=("both", "direct", "other", "stream"), default="both"
    )
    args = p.parse_args()
    if args.stage == "stream":
        direct(args.out, args.work, torch.device(args.device), stream=True)
        raise SystemExit(0)
    if (
        args.stage != "other"
        and json.loads((args.out / "config.json").read_text())["size"] == "135M"
    ):
        direct(args.out, args.work, torch.device(args.device))
    if args.stage != "direct":
        other(args.out, args.work, torch.device(args.device))
