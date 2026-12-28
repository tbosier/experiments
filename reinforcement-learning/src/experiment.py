"""Run paired transfer, retention and memory tests on independent random maps."""

import argparse
import itertools
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import __version__ as safetensors_version
from safetensors.torch import load_file, save_file

from learner import (
    ARMS,
    CASES,
    LAYERS,
    World,
    concatenate,
    evaluate,
    extract_reader,
    initial,
    pretrain,
    quiz,
    sync,
    test_policy,
    train_maze,
)
from tasks import (
    CELLS,
    NAMES,
    TRUTH,
    generate,
    move_goal,
    pack_actions,
    unpack_actions,
)


def config():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path, help="New or empty output folder")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--seeds", type=int, default=128)
    p.add_argument(
        "--first", type=int, default=0, help="First layout and initialization seed"
    )
    p.add_argument(
        "--rng", type=int, default=62911, help="Exploration and bandit RNG seed"
    )
    p.add_argument("--steps", type=int, default=900)
    p.add_argument("--interval", type=int, default=10)
    p.add_argument("--pre-steps", type=int, default=600)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--pre-lr", type=float, default=0.003)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--buffer-steps", type=int, default=64)
    p.add_argument("--replay", type=int, default=128)
    p.add_argument("--target-period", type=int, default=10)
    p.add_argument("--decay-steps", type=int, default=400)
    p.add_argument("--gamma", type=float, default=0.94)
    cfg = p.parse_args()
    if (
        min(
            cfg.seeds,
            cfg.batch,
            cfg.interval,
            cfg.steps,
            cfg.pre_steps,
            cfg.replay,
            cfg.buffer_steps,
            cfg.target_period,
            cfg.decay_steps,
        )
        < 1
        or cfg.first < 0
    ):
        p.error("Counts must be positive and first seed nonnegative")
    if cfg.steps % cfg.interval or cfg.steps < 3 * cfg.interval:
        p.error("Use at least three complete intervals")
    if cfg.out.exists() and any(cfg.out.iterdir()):
        p.error("Choose a fresh output directory")
    return cfg


def section(state, index, n):
    return {k: t[index * n : (index + 1) * n] for k, t in state.items()}


def freeze(state, folder, names, n, device):
    """Save one immutable bank per condition. Verify and reload before transfer."""
    folder.mkdir()
    loaded = []
    for i, name in enumerate(names):
        part = section(state, i, n)
        path = folder / f"{name}.safetensors"
        save_file({k: t.contiguous().cpu() for k, t in part.items()}, path)
        read = load_file(path, device=str(device))
        if any(not torch.equal(v, read[k]) for k, v in part.items()):
            raise ValueError(f"Failed to reload {path}")
        loaded.append(read)
    return concatenate(*loaded)


@torch.no_grad()
def save_skills(state, folder, world):
    n = world.n
    read = freeze(state, folder, CASES, n, world.device)
    x, _, _ = world.groups(1)
    act = evaluate(read, x).view(len(CASES) * n, CELLS, 4).argmax(2).cpu().numpy()
    packed = pack_actions(act)
    path = folder / "actions.bin"
    path.write_bytes(packed)
    if not np.array_equal(act.ravel(), unpack_actions(path.read_bytes())):
        raise ValueError("Failed to restore action table")
    return read


def run(cfg):
    device = torch.device(cfg.device)
    if device.type == "cpu":
        torch.set_num_threads(4)
    else:
        torch.cuda.init()
    started = sync(device)
    seeds = range(cfg.first, cfg.first + cfg.seeds)
    n, k = cfg.seeds, len(CASES)
    out = cfg.out
    skills = out / "skills"
    skills.mkdir(parents=True)
    a = [generate(s, 1) for s in seeds]
    b = [generate(s, 2) for s in seeds]
    moved = [move_goal(m, s) for s, m in zip(seeds, b)]
    meta = {
        "config": {**vars(cfg), "out": str(out)},
        "cases": CASES,
        "arms": ARMS,
        "layers": LAYERS,
        "directions": NAMES,
        "cells": CELLS,
        "command": sys.argv,
        "hardware": torch.cuda.get_device_name()
        if device.type == "cuda"
        else platform.processor(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "numpy": np.__version__,
        "safetensors": safetensors_version,
        "parameters": sum((i + 1) * j for i, j in itertools.pairwise(LAYERS)),
    }
    print(f"{meta['hardware']} | {n} independent pairs | {k} cases", flush=True)
    data = {
        "seeds": np.array(seeds),
        "steps": np.arange(0, cfg.steps + 1, cfg.interval) * cfg.batch,
    }
    base = initial(seeds, device)
    pre, meta["pre_seconds"] = pretrain(base, cfg, device)
    trained = freeze(
        {key: t[n:] for key, t in pre.items()}, skills / "bandit", ARMS[1:], n, device
    )
    pre = concatenate(base, trained)
    data["pre_quiz"] = quiz(pre, cfg, device)
    reader = extract_reader(section(pre, 2, n), device)
    reader_path = skills / "bandit" / "reader.bin"
    reader_path.write_bytes(np.packbits(reader, bitorder="little").tobytes())
    reader = np.unpackbits(
        np.fromfile(reader_path, dtype=np.uint8), bitorder="little"
    ).reshape(n, 64)
    data["reader_acc"] = (reader == TRUTH).mean(1)
    print(
        f"Choice accuracy {data['pre_quiz'].mean(2).round(3).tolist()} | "
        f"extracted reader {data['reader_acc'].mean():.4f}",
        flush=True,
    )

    # One bank per view, and a fresh navigator reading the cached truth predictions.
    fresh = concatenate(pre, pre, base)
    first = World(a, device, reader)
    A, curve, seconds = train_maze(fresh, first, cfg, stage=1, copies=1)
    data["A"] = curve.reshape(k, n, -1)
    data["A_seconds"] = seconds
    A = save_skills(A, skills / "A", first)
    data["A_quiz"] = quiz(A, cfg, device)
    data["A_restored"] = test_policy(A, first).reshape(k, n)
    np.testing.assert_array_equal(data["A_restored"], data["A"][:, :, -1])
    print(
        f"A trained in {seconds[-1]:.2f}s | "
        f"terminal {data['A_restored'].mean(1).round(3)}",
        flush=True,
    )

    # These are parallel counterfactuals. The moved-goal run starts again from
    # the same fresh and A policies, never from any parameters fitted to B.
    for label, mazes in [("B", b), ("moved", moved)]:
        world = World(mazes, device, reader)
        learned, curve, seconds = train_maze(
            concatenate(fresh, A), world, cfg, stage=2, copies=2
        )
        data[label + "_seconds"] = seconds
        data[label + "_fresh"], data[label + "_warm"] = curve.reshape(2, k, n, -1)
        warm = section(learned, 1, n * k)
        if label == "B":
            warm = save_skills(warm, skills / "B", world)
            data["B_quiz"] = quiz(warm, cfg, device)
            data["A_after_B"] = test_policy(warm, first).reshape(k, n)
            changed = [m.recode([s, 614]) for s, m in zip(seeds, mazes)]
            data["B_reworded"] = test_policy(
                warm, World(changed, device, reader)
            ).reshape(k, n)
        print(
            f"{label} trained in {seconds[-1]:.2f}s | "
            f"warm terminal {data[label + '_warm'][:, :, -1].mean(1).round(3)}",
            flush=True,
        )
        del learned, warm, world
    for label, worlds in (("A", a), ("B", b), ("moved", moved)):
        data[label + "_goals"] = np.array([m.goal for m in worlds])
        data[label + "_mean_distance"] = np.array(
            [m.distances().sum() / (CELLS - 1) for m in worlds]
        )
        if label != "moved":
            data[label + "_edges"] = np.stack([m.edges for m in worlds])
            data[label + "_codes"] = np.stack([m.codes for m in worlds])
    if device.type == "cuda":
        meta["peak_allocated"] = torch.cuda.max_memory_allocated()
    for name, value in data.items():
        if not np.isfinite(value).all():
            raise ValueError(f"Non-finite output in {name}")
    np.savez_compressed(out / "data.npz", **data)
    meta["seconds"] = sync(device) - started
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Total {meta['seconds']:.2f}s | saved {out}", flush=True)


if __name__ == "__main__":
    run(config())
