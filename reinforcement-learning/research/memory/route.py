"""Restart with the two saved calibrations. Old and new families are equally common."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file
from sleep import DEV, F, L, N, tick, write


def evaluate(path, d):
    d.mkdir(parents=True)
    m = load_file(path / "memory.safetensors", device="cuda:0")
    rows = []
    for seed in range(211, 223):
        base = m[f"{seed}.initial"]
        active = m[f"{seed}.selective.weight"]
        # Recover evaluation truth by replaying the generator up to the shift.
        rng = torch.Generator(device=DEV).manual_seed(seed)

        def draw(*dims, rng=rng):
            return torch.rand(*dims, device=DEV, generator=rng)

        draw(N, 128, F)
        draw(N, 128)
        devices = draw(N, L, F) * 2 - 1
        devices[:, :, 0] = 1
        assert torch.equal(devices, m[f"{seed}.teacher.X"])
        old = torch.tensor([1.0, 4.0, -5.0, 6.0], device=DEV)[None]
        new = old + 7 * (2 * draw(N, F) - 1)
        rng.manual_seed(9000 + seed)
        x = draw(N, 64, F) * 2 - 1
        x[:, :, 0] = 1

        def predict(w, x=x):
            return (x * w[:, None]).sum(-1)

        for label, truth in [("old", old), ("related", new)]:
            target = predict(truth)
            is_new = label == "related"
            cue = draw(N, 64) < (0.90 if is_new else 0.10)
            a = predict(base)
            b = predict(active)
            hint = torch.where(cue, b, a)
            noise = draw(N, 64) - 0.5
            for name in [
                "latest",
                "base",
                "perfect_label",
                "noisy_label",
                "selective_test",
                "always_test",
            ]:
                begin = tick()
                probe = torch.zeros_like(cue)
                if name == "latest":
                    answer = b
                elif name == "base":
                    answer = a
                elif name == "perfect_label":
                    answer = b if is_new else a
                elif name == "noisy_label":
                    answer = hint
                else:
                    probe = (
                        torch.ones_like(cue)
                        if name == "always_test"
                        else (a - b).abs() > 5.0
                    )
                    answer = torch.where(probe, target + noise, hint)
                elapsed = tick() - begin
                success = ((answer - target).abs() <= 5).float().mean().item()
                checks = probe.float().mean().item()
                rows.append((seed, label, name, success, checks, elapsed))
    write(d / "routing.csv", "seed family method success probes choice_s", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--from-dir", type=Path, default=Path("consolidation"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    evaluate(a.from_dir, a.out)
