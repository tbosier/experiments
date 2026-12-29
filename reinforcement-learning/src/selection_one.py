"""Rehearse one policy using only two flight checkpoints and a small notebook."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from selection_replay import (
    BATCH,
    GPU,
    PUBLISHED,
    STEPS,
    back,
    clock,
    digest,
    init,
    load,
    read,
    save,
    sleep,
)
from selection_train import targets


def extract(root, out, seed, history, method, size, draw):
    folder = root / "confirm" / str(seed)
    parent = root / "prep" / str(seed)
    meta = read(folder / "real.json")
    entry = next(
        (e for e in meta["entries"] if e["draw"] == draw and e["method"] == method),
        None,
    )
    if entry is None:
        raise ValueError("Coverage is deterministic. Use draw 0.")
    actors = read(parent / "transfer.json")
    i = actors["histories"].index(history)
    for path, sha in (
        (folder / "real.safetensors", meta["sha"]),
        (parent / "start.safetensors", actors["sha"]),
        (parent / "teacher.safetensors", actors["teacher_sha"]),
    ):
        if digest(path) != sha:
            raise ValueError(f"Checkpoint mismatch at {path}")
    all_notes = load_file(folder / "real.safetensors")["notes"]
    notes = all_notes[entry["index"], :size].clone()
    assert notes.nbytes == 24 * size
    student = {
        k: w[i : i + 1].clone()
        for k, w in load_file(parent / "start.safetensors").items()
    }
    out.mkdir(parents=True, exist_ok=False)
    save_file({"examples": notes}, out / "notes.safetensors")
    save_file(student, out / "start.safetensors")
    save_file(load_file(parent / "teacher.safetensors"), out / "flight.safetensors")
    back.write(
        out / "source.json",
        {
            "seed": seed,
            "history": history,
            "method": method,
            "draw": draw,
            "size": size,
        },
    )
    print(size, "notes,", notes.nbytes, "raw bytes. Prepared", out)


def rehearse(out, steps):
    """Standalone recovery. No access to any study files outside this directory."""
    spec = read(out / "source.json")
    start = load(out / "start.safetensors")
    teacher = load(out / "flight.safetensors")
    notes = load(out / "notes.safetensors")["examples"].float()
    assert notes.shape == (spec["size"], 12)
    net = sleep.Replay(start, GPU)
    tick = clock()
    x, f = targets(teacher, spec["seed"])
    examples = notes.repeat(BATCH // len(notes), 1)
    states = sleep.tagged(examples[:, :8], False).expand(STEPS, -1, -1)
    labels = examples[:, 8:].expand(STEPS, -1, -1)
    inputs = (torch.cat([x, states], 1), f, labels)
    net.restart(start)
    for k in net.run(inputs, checks=(steps,)):
        if k == steps:
            elapsed = clock() - tick
            filename = out / f"student-{k}.safetensors"
            save(filename, net.net)
            print(
                f"{steps} offline updates in {elapsed:.3f} s including synthetic targets. Saved {filename}"
            )
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    prepare = sub.add_parser("extract")
    prepare.add_argument("out", type=Path)
    prepare.add_argument("--root", type=Path, default=PUBLISHED)
    prepare.add_argument("--seed", type=int, default=201)
    prepare.add_argument("--history", choices=("former", "flight"), default="former")
    prepare.add_argument(
        "--method", choices=("weighted", "coverage", "uniform"), default="weighted"
    )
    prepare.add_argument("--notes", type=int, choices=(16, 64), default=16)
    prepare.add_argument("--draw", type=int, choices=range(5), default=0)
    train = sub.add_parser("rehearse")
    train.add_argument("out", type=Path)
    train.add_argument("--steps", type=int, choices=(64, 512, 3072), default=512)
    args = p.parse_args()
    if args.mode == "extract":
        extract(
            args.root,
            args.out,
            args.seed,
            args.history,
            args.method,
            args.notes,
            args.draw,
        )
    else:
        init()
        rehearse(args.out, args.steps)
