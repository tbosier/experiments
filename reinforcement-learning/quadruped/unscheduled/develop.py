"""Fit one frozen detector and select a passive trigger on distinct development starts."""

import argparse
import json
from pathlib import Path

import torch
from arena import GPU, LENGTH, now
from gait import D, begin, detector, finish, signature, traces
from safetensors.torch import save_file

STEPS = 1800
BATCH = 1024
STARTS = 192


def learn(x, y):
    x = x.view(-1, D)
    buckets = [x[y.flatten() == i] for i in range(3)]
    mean, scale = buckets[0].mean(0), buckets[0].std(0).clamp_min(0.02)
    buckets = [(b - mean) / scale for b in buckets]
    sizes = (BATCH // 2, BATCH // 4, BATCH // 4)
    labels = torch.cat(
        [torch.full((n,), i, dtype=torch.long, device=GPU) for i, n in enumerate(sizes)]
    )
    net = detector()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, fused=True)
    rng = torch.Generator(GPU).manual_seed(78163)
    for step in range(STEPS):
        if step == 1400:
            opt.param_groups[0]["lr"] = 0.0006
        sample = torch.cat(
            [
                b[torch.randint(len(b), (n,), generator=rng, device=GPU)]
                for b, n in zip(buckets, sizes, strict=True)
            ]
        )
        loss = torch.nn.functional.cross_entropy(net(sample), labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval(), mean, scale, [len(b) for b in buckets]


def calibrate(scores, onsets):
    # Calibration uses only pre-fall observations from passive trajectories.
    prob, side, live = scores.unbind(2)
    onset = onsets[0]
    truth = torch.arange(len(onset), device=GPU) % 3
    t = torch.arange(1, LENGTH + 1, device=GPU)[:, None]
    controls = truth == 0
    sweep = []
    for cutoff in (0.55, 0.75, 0.9, 0.97, 0.99, 0.999):
        guess = torch.where((prob >= cutoff) & live.bool(), side, 0)
        valid = guess > 0
        for streak in range(1, 5):
            if streak > 1:
                agree = guess.roll(streak - 1, 0) == guess
                valid &= (t >= streak) & agree
            first = torch.where(valid, t, LENGTH + 1).amin(0)
            which = guess.gather(0, (first.clamp_max(LENGTH) - 1)[None]).squeeze(0)
            timely = (first > onset) & (first <= onset + 10) & (truth == which)
            alarms = torch.where(controls, first <= LENGTH, first <= onset)
            healthy = alarms[controls].float().mean().item()
            early = alarms[~controls].float().mean().item()
            correct = timely[~controls].float().mean().item()
            sweep.append(
                {
                    "cutoff": cutoff,
                    "streak": streak,
                    "healthy_fp": healthy,
                    "early": early,
                    "timely": correct,
                }
            )
    # Maximize correct side within 200ms with two 1% false-alarm caps.
    selected = max(
        sweep,
        key=lambda r: (
            max(r["healthy_fp"], r["early"]) <= 0.01,
            r["timely"],
            -r["healthy_fp"],
            -r["early"],
            -r["streak"],
            r["cutoff"],
        ),
    )
    return selected, sweep


def main(out):
    out.mkdir(exist_ok=False, parents=True)
    start, info = begin()
    t = now()
    x, y = traces("fit", STARTS)
    seconds = now() - t
    print("Development trajectories", seconds, flush=True)
    t = now()
    net, mean, scale, counts = learn(x, y)
    del x, y
    fit = now() - t
    print("Fitted", counts, fit, flush=True)
    t = now()
    scores, onsets = traces("calibrate", STARTS, net, mean, scale)
    selected, curve = calibrate(scores, onsets)
    tune = now() - t
    path = out / "detector.safetensors"
    save_file({**net.state_dict(), "mean": mean, "scale": scale}, path)
    info.update(
        starts=STARTS,
        stream_counts=counts,
        steps=STEPS,
        batch=BATCH,
        collect_s=seconds,
        fit_s=fit,
        calibrate_s=tune,
        selected=selected,
        curve=curve,
        bytes=path.stat().st_size,
        detector=signature(path),
    )
    finish(info, start)
    (out / "development.json").write_text(json.dumps(info, indent=2) + "\n")
    print("Trigger", selected, "elapsed", info["total_s"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    main(p.parse_args().out)
