"""Can the controller find a related calibration by following two links? CUDA only."""

import argparse
import csv
import json
import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

D = 16
B = 256
DEV = "cuda"
KINDS = ["flat_dot", "flat_cosine", "typed_dot", "typed_cosine"]
TESTS = ["same", "larger", "rescaled", "noisy", "replacement"]
NSTEP = 128


def scenes(batch, n, seed, kind):
    rng = torch.Generator(DEV).manual_seed(seed)

    def noise(*shape):
        return torch.randn(*shape, device=DEV, generator=rng)

    def key():
        return F.normalize(noise(batch, n, D), dim=-1)

    def read(x):
        y = F.normalize(
            x + noise(*x.shape) * (0.16 if kind == "noisy" else 0.035), dim=-1
        )
        gain = noise(*x.shape[:-1], 1).clamp(-2, 2)
        return y * (gain * (1.15 if kind == "rescaled" else 0.20)).exp()

    i = torch.arange(batch, device=DEV)
    query = torch.randint(n, (batch,), generator=rng, device=DEV)
    device = key()
    valve = key()
    targets = (noise(batch, n) > 0).float() * 2 - 1
    perm = noise(batch, n).argsort(1)
    take = i[:, None], perm
    q = read(device[i, query])
    devices = read(device)
    parts = read(valve)
    sensor = read(valve[take])
    values = targets[take]
    truth = targets[i, query]
    if kind == "replacement":
        truth = torch.where(noise(batch) > 0, -truth, truth)
    return q, devices, parts, sensor, values, truth


def similarity(q, k, cosine):
    if cosine:
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    return (q[:, None] * k).sum(-1)


def lookup(x, cos=True, hop=True):
    q, k, v, u, r, _ = x
    if hop:
        mid = similarity(q, k, cos).argmax(1)
        q = v[torch.arange(q.size(0), device=DEV), mid]
    return r.gather(1, similarity(q, u, cos).argmax(1)[:, None]).flatten()


class Memory(nn.Module):
    """Two cross-attention operations. Typed routing masks out unrelated edges."""

    def __init__(self, kind):
        super().__init__()
        self.typed = kind.startswith("typed")
        self.cos = kind.endswith("cosine")
        self.query = nn.ModuleList(nn.Linear(D, D, bias=False) for _ in range(2))
        self.key = nn.ModuleList(nn.Linear(D, D, bias=False) for _ in range(2))
        self.temp = nn.Parameter(torch.tensor([1.8, 1.8]))

    def read(self, q, k, v, hop):
        logits = similarity(self.query[hop](q), self.key[hop](k), self.cos)
        a = (self.temp[hop].exp().clamp_max(30) * logits).softmax(1)
        return torch.bmm(a[:, None], v).squeeze(1)

    def forward(self, x):
        q, k, v, u, r, _ = x
        if self.typed:
            z = self.read(q, k, v, 0)
            return self.read(z, u, r.unsqueeze(-1), 1).squeeze(-1)
        # Values have separate slots for the next key and the measured bit.
        # A value of zero in the missing slot carries no information.
        full = torch.cat([k, u], 1)
        z = self.read(q, full, torch.cat([v, torch.zeros_like(v)], 1), 0)
        return self.read(
            z, full, torch.cat([torch.zeros_like(r), r], 1).unsqueeze(-1), 1
        ).squeeze(-1)


def tick():
    torch.cuda.synchronize()
    return time.perf_counter()


def measure(scores, y):
    # Guess the long tail above zero, otherwise the short one. Abstain below a margin.
    good = (scores.sign() == y).float()
    test = scores.abs() < 0.45
    return [good.mean(), test.float().mean(), torch.where(test, 1.0, good).mean()]


def train(kind, seed):
    torch.manual_seed(81000 + seed)
    model = Memory(kind).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=0.011, fused=True)
    valid = scenes(512, 8, 72000 + seed, "same")
    passed = -1
    train_s = 0
    first_s = 0
    validation_s = 0
    for j in range(0, NSTEP + 1, 8):
        if j:
            t = tick()
            for step in range(j - 8, j):
                x = scenes(B, 8, 400000 + seed * 1000 + step, "same")
                y = model(x)
                loss = F.softplus(-5 * y * x[-1]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            train_s += tick() - t
        with torch.no_grad():
            t = tick()
            ok = measure(model(valid), valid[-1])[0].item()
            validation_s += tick() - t
            if passed < 0 and ok >= 0.90:
                passed = j
                first_s = train_s
    return model.eval(), passed, first_s, train_s, validation_s


def main(d, dev):
    d.mkdir(parents=True)
    t0 = tick()
    train(KINDS[0], 8)
    setup = tick() - t0
    rows = []
    models = {}
    for seed in range(10, 11) if dev else range(120, 128):
        readers = {
            "unlinked": (lambda x: lookup(x, True, False), 0, 0, 0, 0),
            "dot_chain": (lambda x: lookup(x, False), 0, 0, 0, 0),
            "cosine_chain": (lookup, 0, 0, 0, 0),
        }
        for j in range(len(KINDS)):
            kind = KINDS[(seed + j) % 4]
            m, p, first, full, vs = train(kind, seed)
            readers[kind] = (m, p, first, full, vs)
            for k, v in m.state_dict().items():
                models[f"{seed}.{kind}.{k}"] = v.detach()
        with torch.no_grad():
            for i, kind in enumerate(TESTS):
                n = 32 if kind == "larger" else 8
                x = scenes(2048, n, 904000 + seed * 10 + i, kind)
                for name, (fn, p, first, full, vs) in readers.items():
                    result = fn(x)
                    if not torch.isfinite(result).all():
                        raise ValueError(name)
                    metrics = torch.stack(measure(result, x[-1])).tolist()
                    t = tick()
                    for _ in range(10):
                        fn(x)
                    ms = (tick() - t) * 100
                    size = (
                        sum(v.numel() * 4 for v in fn.parameters())
                        if name in KINDS
                        else 0
                    )
                    rows.append(
                        {
                            "seed": seed,
                            "method": name,
                            "world": kind,
                            "n": n,
                            "accuracy": metrics[0],
                            "probe": metrics[1],
                            "assisted": metrics[2],
                            "first90": p,
                            "first_s": first,
                            "train_s": full,
                            "validation_s": vs,
                            "model_bytes": size,
                            "memory_bytes": n * (3 * D + 1) * 4,
                            "inference_ms_2048": ms,
                        }
                    )
                if dev:
                    print(
                        kind,
                        [(r["method"], round(r["accuracy"], 3)) for r in rows[-7:]],
                    )
        print("completed", seed, flush=True)
    save_file(models, d / "models.safetensors")
    with (d / "links.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (d / "links.json").write_text(
        json.dumps(
            {
                "warmup_s": setup,
                "total_s": tick() - t0,
                "device": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "training_updates": NSTEP,
                "batch": B,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dev", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    main(a.out, a.dev)
