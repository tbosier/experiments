"""Compare a dense WikiText-2 adaptation to removable low-rank changes."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

MODELS = {
    "135M": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
    "360M": "f8027fd0eaeea54caa13c31d31b9fdc459c38b49",
}
DATA_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
WINDOW = 256
BATCH = 16
SEEDS = (73, 74, 75)
LR = 2e-5
RANKS = (1, 4, 16, 64, 128)


def load(size, device):
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    name = "HuggingFaceTB/SmolLM2-" + size
    rev = MODELS[size]
    for f in ("config.json", "model.safetensors", "tokenizer.json"):
        directory = Path(hf_hub_download(name, f, revision=rev)).parent
    tok = Tokenizer.from_file(str(directory / "tokenizer.json"))
    net = AutoModelForCausalLM.from_pretrained(
        directory,
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation="sdpa",
    )
    net.requires_grad_(False).eval().to(device)
    params = {
        k: p
        for k, p in net.named_parameters()
        if k.startswith("model.layers.") and p.ndim == 2
    }
    assert len(params) == 7 * net.config.num_hidden_layers
    return net, params, tok


def corpus(tokenizer, split, device):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    name = f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet"
    file = hf_hub_download(
        "Salesforce/wikitext", name, repo_type="dataset", revision=DATA_REV
    )
    text = "".join(pq.read_table(file, columns=["text"])["text"].to_pylist())
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    # Keep all complete nonoverlapping windows. The first token in each is context.
    return torch.tensor(ids[: len(ids) // WINDOW * WINDOW], device=device).reshape(
        -1, WINDOW
    )


def clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def logits(net, x):
    with torch.autocast(
        device_type=x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda
    ):
        return net(x[:, :-1], use_cache=False).logits


def losses(z, x):
    return F.cross_entropy(
        z.float().flatten(0, 1), x[:, 1:].flatten(), reduction="none"
    ).view(len(x), -1)


@torch.no_grad()
def score(net, x):
    net.eval()
    rows = []
    for b in x.split(BATCH):
        z = logits(net, b)
        rows.append(
            torch.stack(
                (
                    losses(z, b).double().mean(1),
                    (z.argmax(2) == b[:, 1:]).double().mean(1),
                ),
                1,
            )
        )
    return torch.cat(rows).cpu().numpy()


def printscore(name, values):
    loss, acc = values.mean(0)
    print(name, "ppl", round(math.exp(loss), 4), "acc", round(100 * acc, 3), flush=True)


@torch.no_grad()
def restore(params, base):
    for k, p in params.items():
        p.copy_(base[k])


def fit(net, train, params, seed, lr):
    net.train()
    for p in params.values():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(
        params.values(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0, fused=train.is_cuda
    )
    order = (
        torch.arange(len(train), device=train.device)
        if seed is None
        else torch.randperm(
            len(train), generator=torch.Generator().manual_seed(seed)
        ).to(train.device)
    )
    parts = order.split(BATCH)
    history = []
    t = clock(train.device)
    for i, idx in enumerate(parts):
        factor = min(
            (i + 1) / max(1, 0.05 * len(parts)),
            0.55 + 0.45 * math.cos(math.pi * max(0, i / len(parts) - 0.05) / 0.95),
        )
        opt.param_groups[0]["lr"] = lr * factor
        x = train[idx]
        opt.zero_grad(set_to_none=True)
        loss = losses(logits(net, x), x).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0)
        opt.step()
        history.append(loss.detach())
        if (i + 1) % 150 == 0 or i == len(parts) - 1:
            print(
                seed,
                i + 1,
                len(parts),
                "train loss",
                round(torch.stack(history[-100:]).mean().item(), 4),
                "s",
                round(clock(train.device) - t, 2),
                flush=True,
            )
    elapsed = clock(train.device) - t
    for p in params.values():
        p.grad = None
        p.requires_grad_(False)
    net.eval()
    return torch.stack(history).cpu().numpy(), elapsed


def train_runs(out, work, size, seeds, device):
    out.mkdir(exist_ok=False, parents=True)
    work.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(741)
    net, params, tok = load(size, device)
    base = {k: p.detach().clone() for k, p in params.items()}
    x = corpus(tok, "train", device)
    val = corpus(tok, "validation", device)
    raw = score(net, val)
    printscore("validation base", raw)
    np.savez_compressed(out / "validation-base.npz", scores=raw)
    cfg = {
        "size": size,
        "model_revision": MODELS[size],
        "data_revision": DATA_REV,
        "seeds": seeds,
        "ranks": RANKS,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "batch": BATCH,
        "lr": LR,
        "window": WINDOW,
        "blocks": len(x),
        "val_blocks": len(val),
        "parameters": sum(p.numel() for p in net.parameters()),
        "updated": sum(v.numel() for v in params.values()),
        "matrices": len(params),
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(cfg, flush=True)
    for seed in seeds:
        restore(params, base)
        history, elapsed = fit(net, x, params, seed, LR)
        val_scores = score(net, val)
        printscore(f"validation {seed}", val_scores)
        delta = {
            k: (p.detach() - base[k]).to(dtype=torch.float16, device="cpu")
            for k, p in params.items()
        }
        save_file(delta, work / f"dense-{seed}.safetensors")
        np.savez_compressed(
            out / f"training-{seed}.npz",
            loss=history,
            validation=val_scores,
            seconds=elapsed,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--size", choices=MODELS, default="135M")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = p.parse_args()
    train_runs(args.out, args.work, args.size, args.seeds, torch.device(args.device))
