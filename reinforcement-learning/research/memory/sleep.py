"""One measurement per visit. Compare a lookup with a compressed calibration."""

import argparse
import csv
import json
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

DEV = "cuda"
N = 1024
L = 12
F = 4
METHODS = [
    "fresh",
    "static",
    "notes",
    "update",
    "sleep",
    "sleep_notes",
    "reject_outliers",
    "selective",
]


def tick():
    torch.cuda.synchronize()
    return time.perf_counter()


def run(seed, records, stats, checkpoints):
    rng = torch.Generator(device=DEV).manual_seed(seed)

    def draw(*shape):
        return torch.rand(*shape, device=DEV, generator=rng)

    def x(m):
        X = 2 * draw(N, m, F) - 1
        X[:, :, 0] = 1.0
        return X

    def predict(z, w):
        return (z * w[:, None, :]).sum(-1)

    # Three standardized equipment readings and an intercept. Noise bounded to 0.5 mL.
    original = torch.tensor([1.0, 4.0, -5.0, 6.0], device=DEV).expand(N, -1)
    source = x(128)
    sy = predict(source, original) + draw(N, 128) - 0.5
    device = x(L)
    current = original + 7 * (2 * draw(N, F) - 1)
    special = draw(N, L) < 0.15
    tail = predict(device, current) + special * (
        torch.where(draw(N, L) < 0.5, 14.0, -14.0)
    )
    observed = tail + draw(N, L) - 0.5
    old = x(32)
    other = x(L * 32).reshape(N, L, 32, F)
    independent = x(32)
    shifts = original + 7 * (2 * draw(N, F) - 1)
    eye = torch.eye(F, device=DEV)[None]

    def fit(z, r, w, wt):
        # Exact least-squares distillation from the recorded measurements.
        a = (z * wt.unsqueeze(-1)).transpose(1, 2)
        info = a @ z + 0.30 * eye
        rhs = (a @ r.unsqueeze(-1)).squeeze(-1) + 0.30 * w
        return torch.linalg.solve_ex(info, rhs.unsqueeze(-1))[0].squeeze(-1)

    t = tick()
    base = fit(source, sy, torch.zeros_like(original), torch.ones_like(sy))
    stats.append((seed, "initial", 0, tick() - t))

    def success(y, target):
        return (abs(y - target) <= 5.0).float().mean()

    for name in METHODS:
        w = base.clone()
        for j in range(L):
            z = device[:, : j + 1]
            r = observed[:, : j + 1]
            # Each batch of independent kitchens has one new visit.
            t = tick()
            keep = torch.zeros_like(r, dtype=torch.bool)
            if name == "notes":
                keep.fill_(True)
            elif name == "update":
                row = z[:, -1]
                delta = r[:, -1] - (row * w).sum(-1)
                w = w + row * (delta / (row.square().sum(-1) + 0.3))[:, None]
            elif name not in {"static"}:
                start = base if name != "fresh" else torch.zeros_like(base)
                wt = torch.ones_like(r)
                w = fit(z, r, start, wt)
                if name in {"selective", "reject_outliers"}:
                    for _ in range(3):
                        wt = 2.5 / (r - predict(z, w)).abs().clamp_min(2.5)
                        w = fit(z, r, start, wt)
                    if name == "selective":
                        keep = (r - predict(z, w)).abs() > 4.5
                if name == "sleep_notes":
                    keep.fill_(True)
            stats.append((seed, name, j + 1, tick() - t))
            # Score once with notes and once immediately after removing all lookups.
            alone = predict(z, w)
            with_notes = torch.where(keep, r, alone)
            u = other[:, j]
            row = torch.stack(
                [
                    success(with_notes, tail[:, : j + 1]),
                    success(alone, tail[:, : j + 1]),
                    success(predict(u, w), predict(u, current)),
                    success(predict(old, w), predict(old, original)),
                    success(predict(independent, w), predict(independent, shifts)),
                    keep.float().sum(1).mean(),
                    (predict(u, w) - predict(u, current)).abs().mean(),
                ]
            )
            records.append([seed, name, j + 1, *row.tolist()])
        # Last-stage weights alone, with notes separate. Padded storage for all trials.
        checkpoints[f"{seed}.{name}.weight"] = w.contiguous().clone()
        if name in {"notes", "sleep_notes", "selective"}:
            checkpoints[f"{seed}.{name}.notes"] = (
                torch.where(keep, r, torch.nan).contiguous().clone()
            )
    checkpoints[f"{seed}.teacher.X"] = device
    checkpoints[f"{seed}.teacher.y"] = observed
    checkpoints[f"{seed}.initial"] = base


def write(path, header, rows):
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header.split())
        w.writerows(rows)


def main(folder):
    folder.mkdir(parents=True)
    records = []
    stats = []
    models = {}
    start = tick()
    run(16, [], [], {})
    setup = tick() - start
    for seed in range(211, 223):
        run(seed, records, stats, models)
    for name, values in models.items():
        if not name.endswith(".notes") and not torch.isfinite(values).all():
            raise ValueError(name)
    save_file(models, folder / "memory.safetensors")
    elapsed = tick() - start
    metadata = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "setup_s": setup,
        "total_s": elapsed,
        "lifetimes": N,
        "visits": L,
        "seeds": 12,
        "bytes": (folder / "memory.safetensors").stat().st_size,
    }
    (folder / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    write(
        folder / "sleep.csv",
        "seed method visit remembered stripped unseen old unrelated notes mae",
        records,
    )
    write(folder / "costs.csv", "seed method visit seconds", stats)
    print(metadata)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
