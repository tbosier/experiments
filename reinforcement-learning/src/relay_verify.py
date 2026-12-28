"""Independent CPU flight simulation and export of observed paths for the chart."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file

from relay_agent import scores
from relay_fuse import assemble, read_plan, stack
from relay_sleep import FLIGHT_TEST_SEED
from relay_world import RADIUS, courses


def policy(weights):
    def act(x):
        for i in range(3):
            x = x @ weights[f"w{i}"] + weights[f"b{i}"]
            if i != 2:
                x = np.tanh(x)
        return x[..., 0] > 0

    return act


def fly(data, radius, act, n):
    """Simulate legs directly in NumPy without the training state machine."""
    y, v = (
        np.broadcast_to(data[:, :2].T[:, :, None], (2, len(data), n))
        .transpose(0, 2, 1)
        .copy()
    )
    alive = np.ones_like(y, bool)
    total = np.zeros_like(y, int)
    history = [y.copy()]
    pulses = []
    for leg in range(12):
        col = 2 + 3 * leg
        target, d, g = data[:, col : col + 3].T
        preview = data[:, col + 3] if leg < 11 else np.zeros_like(d)
        for j in range(24):
            remaining = 24 - j
            c = target - 0.0075 * remaining * d
            obs = np.stack(
                np.broadcast_arrays(y, v, c, d, c - y, remaining / 24, g, preview), -1
            ).astype(np.float32)
            a = act(obs)
            pulses.append(a & alive)
            v = np.where(a, np.float32(1), np.maximum(v - (0.26 + 0.04 * g), -1.5))
            y = y + 0.05 * v
            history.append(np.where(alive, y, np.nan))
            alive &= np.abs(y) <= 1
        alive &= np.abs(y - target) <= radius
        total += alive
    return total, np.stack(history, -1), np.stack(pulses, -1)


def check(folder):
    meta = json.loads((folder / "run.json").read_text())
    plan = read_plan(folder / "wiring.json")
    seeds, arms = meta["seeds"], meta["arms"]
    cases = 32
    data = courses(cases, meta["test_seed"], "cpu").numpy()
    radius = meta.get("radius", RADIUS)
    results = np.load(folder / "measurements.npz")
    initial = stack([assemble(s, a, plan) for a in arms for s in seeds], "cpu")
    selection = ["scratch", "000", "100", "010", "111", "rule"]
    traces = {}
    observed = {}
    for stage in ("initial", "milestone", "final"):
        weights = (
            {k: v.numpy() for k, v in initial.items()}
            if stage == "initial"
            else load_file(str(folder / f"{stage}.safetensors"))
        )
        counts, y, tap = fly(data, radius, policy(weights), len(arms) * len(seeds))
        reference = results[stage][..., :cases].reshape(counts.shape)
        mismatch = int((counts != reference).sum())
        observed[stage] = [int(counts.size), mismatch]
        print(
            folder,
            stage,
            "GPU vs CPU",
            mismatch,
            "differences in",
            counts.size,
            flush=True,
        )
        if mismatch > counts.size * 0.001:
            raise ValueError("Flight replay mismatch")
        traces[stage] = {}
        for name in selection:
            i = arms.index(name) * len(seeds)
            show = []
            for j in range(cases):
                trail = y[i, j]
                if counts[i, j] != reference[i, j]:
                    raise ValueError("Trace differed from recorded score")
                show.append(
                    {
                        "passed": int(counts[i, j]),
                        "heights": np.rint(10000 * trail[np.isfinite(trail)])
                        .astype(int)
                        .tolist(),
                        "pulses": np.flatnonzero(tap[i, j]).tolist(),
                    }
                )
            traces[stage][name] = show
    net = load_file(str(folder / "sleep/agent.safetensors"))
    batch = load_file(str(folder / "sleep/replay.safetensors"))
    for k, w in net.items():
        np.testing.assert_array_equal(w, batch[k][0])
    trials = courses(512, FLIGHT_TEST_SEED, "cpu").numpy()
    counts, _, _ = fly(trials, radius, lambda x: scores(net, "fly", x)[..., 1] > 0, 1)
    recorded = np.load(folder / "sleep/flights.npz")["captures"][2, 0]
    np.testing.assert_array_equal(counts[0], recorded)
    observed["portable"] = [512, 0]
    x = np.random.default_rng(17).normal(size=(256, 8)).astype(np.float32)
    for task, cue in (("land", 0), ("fly", 2)):
        z = np.c_[x, np.full(len(x), cue, np.float32)]
        for i in range(3):
            z = z @ net[f"w{i}"] + net[f"b{i}"]
            if i != 2:
                z = np.tanh(z)
        expected = z[:, :4] if task == "land" else np.c_[np.zeros(len(x)), z[:, 4]]
        np.testing.assert_allclose(scores(net, task, x), expected, atol=1e-6)
    (folder / "verify.json").write_text(json.dumps(observed, indent=2) + "\n")
    ok = results["validation"][:, :, 0].mean(-1) >= meta["target"]
    both = ok[1:] & ok[:-1]
    steps = np.where(both.any(0), (both.argmax(0) + 1) * meta["stride"], meta["budget"])
    return {
        "paths": traces,
        "courses": data[:, 2::3].astype(float).round(6).tolist(),
        "radius": radius,
        "budget": meta["budget"],
        "milestone": dict(zip(arms, steps.tolist(), strict=True)),
        "seed": seeds[0],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    traces = [check(folder) for folder in (args.root, args.root / "precision")]
    template = Path(__file__).with_name("relay_explorer.html")
    if template.exists():
        (args.root / "explorer.html").write_text(
            template.read_text().replace(
                "/*DATA*/", json.dumps(traces, separators=(",", ":"))
            )
        )
