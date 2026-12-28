"""Carry the practiced agents into new ordinary mazes and a sequence of locked rooms."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from analyze import crossing
from curriculum import expand, prior_retention
from learner import concatenate, initial, sync, train_maze
from locks import READERS, STATES, LockedWorld, NewPlain, compile_readers
from rules import PAIRS, SINGLES, label
from tasks import pack_actions, unpack_actions


def load_bank(root, keys, path, n, device):
    weights = load_file(root / path)
    return {
        name: {k: t[i, :n].to(device) for k, t in weights.items()}
        for i, name in enumerate(keys)
    }


def log(stage, curves, cfg):
    idx, hit = crossing(curves)
    steps = idx * cfg.batch * cfg.interval
    print(
        f"{stage} | moves {np.round(steps.mean(1)).astype(int)} | reached {hit.sum(1)} "
        f"| final {curves[:, :, -1].mean(1).round(2)}",
        flush=True,
    )


def run(args):
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(4)
    begin = sync(device)
    metadata = json.loads((args.root / "run.json").read_text())
    n = args.seeds or metadata["seeds"]
    if n > metadata["seeds"]:
        raise ValueError("Requested more agents than the source bank")
    seeds = range(n)
    archive = args.out or args.root / "navigation"
    archive.mkdir(parents=True)
    bank = load_bank(
        args.root, metadata["retained"], "curricula.safetensors", n, device
    )
    short = load_bank(args.root, SINGLES, "short.safetensors", n, device)
    tables = compile_readers(bank, short)
    path = archive / "readers.bin"
    path.write_bytes(np.packbits(tables, bitorder="little").tobytes())
    read = np.unpackbits(np.fromfile(path, dtype=np.uint8), bitorder="little").reshape(
        tables.shape
    )
    np.testing.assert_array_equal(read, tables)
    tables = read.astype(bool)

    # Only this calibration baseline lacks the original quiz and maze history.
    fresh = expand(initial(seeds, device), seeds)
    direct = ["scratch", *[label(i) for i in bank]]
    methods = direct + list(READERS)
    print("Order", methods, flush=True)
    cfg = argparse.Namespace(
        batch=32,
        interval=10,
        lr=0.003,
        steps=args.plain_steps,
        gamma=0.94,
        replay=128,
        buffer_steps=64,
        target_period=10,
        decay_steps=400,
        rng=args.rng,
    )
    data = {}
    start = concatenate(fresh, *bank.values())
    out, curve, t = train_maze(start, NewPlain(seeds, device), cfg, 97, len(direct))
    data["plain"] = curve.reshape(len(direct), n, -1)
    data["plain_time"] = t
    log("Plain", data["plain"], cfg)
    del out
    k = len(methods)
    cfg.steps = args.steps
    cfg.decay_steps = args.decay
    # Each separately callable reader gets the original navigator, with no
    # additional navigation updates. Direct policies carry their practiced weights.
    current = concatenate(start, *([bank[0]] * len(READERS)))

    def world(stage, repeat=0):
        return LockedWorld(
            seeds,
            stage,
            device,
            tables,
            bank[PAIRS],
            methods,
            repeat,
            metadata["seeds"] // 2,
        )

    rows = []
    for stage in range(1, args.length + 1):
        game = world(stage)
        if stage == 1:
            first = game
        current, curve, t = train_maze(current, game, cfg, 200 + stage, k)
        curves = curve.reshape(k, n, -1)
        log(f"Locked {stage}", curves, cfg)
        score, actions = game.test(current)
        np.testing.assert_array_equal(score, curves[:, :, -1])
        binary = archive / f"stage_{stage:02}.bin"
        binary.write_bytes(pack_actions(actions))
        np.testing.assert_array_equal(
            unpack_actions(binary.read_bytes()), actions.ravel()
        )
        # Retain complete rolling checkpoints at the beginning and end. Every
        # stage gets an exact policy table, plus all training maps and goals.
        if stage == 1 or stage == args.length:
            path = archive / f"stage_{stage:02}.safetensors"
            save_file(
                {key: val.cpu().contiguous() for key, val in current.items()}, path
            )
            restored = load_file(path, device=str(device))
            for key in current:
                assert torch.equal(current[key], restored[key])
            current = restored
        changed = world(stage, 1)
        recoded, _ = changed.test(current)
        print(
            f"Reworded {stage} | {recoded.mean(1).round(3)} | "
            f"reader accuracy {changed.accuracy.mean(1).round(3)}",
            flush=True,
        )
        rows.append(
            {
                "curves": curves,
                "time": t,
                "reader": game.accuracy,
                "recoded": recoded,
                "reader_recoded": changed.accuracy,
                "edges": game.edges.cpu().numpy(),
                "goals": game.goals.cpu().numpy(),
                "valid": game.eval_starts.cpu().numpy(),
                "keys": np.array([m.key for m in game.boards]),
                "on_first": first.test(current)[0],
                "on_prior": prior_retention(current, seeds, device).cpu().numpy(),
            }
        )
    data.update({key: np.stack([row[key] for row in rows]) for key in rows[0]})
    data["steps"] = np.arange(0, cfg.steps + 1, cfg.interval) * cfg.batch
    data["plain_steps"] = np.arange(0, args.plain_steps + 1, cfg.interval) * cfg.batch
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Invalid measurement")
    np.savez_compressed(archive / "navigation.npz", **data)
    info = {
        "methods": methods,
        "direct": direct,
        "readers": READERS,
        "seeds": n,
        "length": args.length,
        "cfg": vars(cfg),
        "plain_steps": args.plain_steps,
        "states": STATES,
        "reader_shape": tables.shape,
        "seconds": sync(device) - begin,
    }
    (archive / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"Completed in {info['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--seeds", type=int)
    p.add_argument("--plain-steps", type=int, default=900)
    p.add_argument("--steps", type=int, default=1800)
    p.add_argument("--decay", type=int, default=600)
    p.add_argument("--length", type=int, default=4)
    p.add_argument("--rng", type=int, default=805201)
    args = p.parse_args()
    if (
        args.length < 1
        or min(args.steps, args.plain_steps) < 30
        or args.steps % 10
        or args.plain_steps % 10
    ):
        p.error("Choose positive length and at least three 10-update intervals")
    run(args)
