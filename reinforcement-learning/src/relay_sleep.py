"""Offline replay into a single actor shared between two control problems."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from relay_fuse import forward, fresh, layout, read_plan, source, stack
from relay_world import PER_LEG, RADIUS, courses, evaluate

N_TEST = 512
FLIGHT_TEST_SEED = 825110
STEPS = 3072
BATCH = 256
MODES = ("teachers", "new_only", "replay", "compact")


def output(w, x):
    for i in range(3):
        x = torch.baddbmm(w[f"b{i}"], x, w[f"w{i}"])
        if i < 2:
            x = x.tanh()
    return x


def tagged(x, flying):
    return torch.cat([x, torch.full_like(x[..., :1], 2.0 if flying else 0.0)], -1)


def expand(lander):
    # Original lander logits are unchanged. One cue column and one pulse logit.
    net = {k: v.clone() for k, v in lander.items()}
    net["w0"] = F.pad(net["w0"], (0, 0, 0, 1))
    net["w2"] = F.pad(net["w2"], (0, 1))
    net["b2"] = F.pad(net["b2"], (0, 1))
    return net


def dream(n, generator, device):
    """Independent synthetic observations, no simulator, trajectories or reward."""
    z = torch.rand((n, BATCH, 18), generator=generator, device=device) * 2 - 1
    h, v, y, d, g, preview, t = z[..., :7].unbind(-1)
    t = ((t + 1) * 0.5 * PER_LEG).floor().add(1).clamp_max(PER_LEG) / PER_LEG
    c = 0.46 * y - 0.0075 * PER_LEG * t * d
    course = torch.stack(
        [h, 1.25 * v - 0.25, c, d, c - h, t, g, 0.46 * preview], dim=-1
    )
    # Mix broad approach states and near-touchdown states.
    x, y, vx, vy, a, w, l, r, s, mode, contact = z[..., 7:].unbind(-1)
    scale = torch.where(mode > 0, 1.0, 0.2)
    height = (y + 1) * 0.75 * scale.square()
    near = (mode < 0) & (contact < 0)
    height = torch.where(near, 0.01 * s, height)
    land = torch.stack(
        [
            x * 0.7 * scale,
            height,
            vx * 0.85 * scale,
            (vy - 0.25) * 0.9 * scale,
            a * 0.65 * scale,
            w * 0.9 * scale,
            (l > 0) & near,
            (r > 0) & near,
        ],
        dim=-1,
    )
    return course, land


def trainable(net):
    for v in net.values():
        v.requires_grad_(True)
    return net


def pulse_loss(student, teacher):
    # Temperature two. The small regression term preserves large margins, too.
    return (
        4
        * F.binary_cross_entropy_with_logits(
            student / 2, (teacher / 2).sigmoid(), reduction="none"
        )
        + 0.005 * (student - teacher).square()
    )


def land_loss(student, teacher):
    ce = -4 * (F.log_softmax(student / 2, -1) * F.softmax(teacher / 2, -1)).sum(-1)
    difference = student - teacher
    return ce + 0.01 * (difference - difference.mean(-1, keepdim=True)).square().mean(
        -1
    )


def raw_size(w):
    return sum(x[0].numel() * x.element_size() for x in w.values())


def teachers(folder, device):
    meta = json.loads((folder / "run.json").read_text())
    plan = read_plan(folder / "wiring.json")
    seeds = meta["seeds"]
    pilot = stack([source(plan["full"]["skill"], s, True) for s in seeds], device)
    i = meta["arms"].index("111") * len(seeds)
    f = load_file(folder / "final.safetensors")
    flight = {k: v[i : i + len(seeds)].to(device) for k, v in f.items()}
    return pilot, flight, seeds, layout(plan)


def run(folder, device, steps):
    torch.set_num_threads(1)
    out = folder / "sleep"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "run.json").exists():
        raise FileExistsError("Choose a fresh folder")
    pilot, flight, seeds, shape = teachers(folder, device)
    radius = json.loads((folder / "run.json").read_text()).get("radius", RADIUS)
    n = len(seeds)
    gen = torch.Generator(device=device).manual_seed(627041)
    shared = trainable({k: v.repeat(2, 1, 1) for k, v in expand(pilot).items()})
    small = trainable(stack([fresh(seed, (32, 32)) for seed in seeds], device))
    params = [*shared.values(), *small.values()]
    opt = torch.optim.Adam(params, lr=0.002, fused=device.type == "cuda")
    start = time.monotonic()
    for i in range(steps):
        x, y = dream(n, gen, device)
        target = forward(flight, x, shape)
        land_target = output(pilot, y)
        z = output(shared, tagged(x, True).repeat(2, 1, 1))[..., 4]
        z_small = forward(small, x)
        predictions = output({k: v[n:] for k, v in shared.items()}, tagged(y, False))[
            ..., :4
        ]
        if i == 0:
            torch.testing.assert_close(predictions, land_target, rtol=1e-5, atol=1e-5)
        mimic = pulse_loss(z, target.repeat(2, 1)).mean(1).sum()
        rehearse = land_loss(predictions, land_target).mean(1).sum()
        loss = mimic + rehearse + pulse_loss(z_small, target).mean(1).sum()
        opt.param_groups[0]["lr"] = 0.002 * (1 - 0.92 * i / steps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (i + 1) % 512 == 0:
            print(
                "Offline updates", i + 1, "loss", float(loss.detach()) / n, flush=True
            )
    if not all(torch.isfinite(p).all().item() for p in params):
        raise ValueError("Non-finite shared policy")
    elapsed = time.monotonic() - start
    trials = courses(N_TEST, FLIGHT_TEST_SEED, device)
    original = evaluate(lambda x: forward(flight, x, shape), n, trials, radius)
    combined = evaluate(
        lambda x: output(shared, tagged(x, True))[..., 4], 2 * n, trials, radius
    )
    tiny = evaluate(lambda x: forward(small, x), n, trials, radius)
    captures = (
        torch.cat([original, combined, tiny]).view(len(MODES), n, -1).cpu().numpy()
    )
    np.savez_compressed(out / "flights.npz", captures=captures)
    for k, name in enumerate(MODES[1:3]):
        net = {
            a: v[k * n : (k + 1) * n].detach().contiguous() for a, v in shared.items()
        }
        save_file(net, out / f"{name}.safetensors")
        if name == "replay":
            save_file({a: v[0] for a, v in net.items()}, out / "agent.safetensors")
    save_file(small, out / "compact.safetensors")
    meta = {
        "modes": MODES,
        "seeds": seeds,
        "seconds": elapsed,
        "flight_seed": FLIGHT_TEST_SEED,
        "count": N_TEST,
        "updates": steps,
        "batch": BATCH,
        "raw_bytes": {
            "pilot": raw_size(pilot),
            "flight": raw_size(flight),
            "shared": raw_size(shared),
            "compact_flight": raw_size(small),
        },
    }
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta, flush=True)
    print(
        "Beacons",
        captures.mean((1, 2)),
        "Completion",
        (captures == 12).mean((1, 2)),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--steps", type=int, default=STEPS)
    args = parser.parse_args()
    run(args.folder, torch.device(args.device), args.steps)
