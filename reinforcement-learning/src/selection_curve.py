"""Fill the 64–512 gap without changing the original students or their evaluations."""

import argparse
from pathlib import Path

import torch

from selection_replay import (
    GPU,
    HISTORIES,
    OLD,
    SEEDS,
    STEPS,
    Record,
    clock,
    digest,
    init,
    load,
    read,
    sleep,
    slice_net,
    stack,
)
from selection_train import Parallel, plans, targets

CHECKS = (64, 128, 256, 512)


def inspect(student, key, parent, baseline, rec, elapsed):
    """Demand exact equality at both surrounding checkpoints for every history."""
    if key["steps"] in (CHECKS[0], CHECKS[-1]):
        original = slice_net(parent, baseline[key["history"], key["steps"]])
        if not all(torch.equal(t, student[k]) for k, t in original.items()):
            raise ValueError(
                f"Different trajectory at {key}. Check device and kernels."
            )
    else:
        rec.add(student, key, elapsed)


def run(root, split):
    old = split == "archived"
    engine = None
    for seed in SEEDS if old else read(root / "confirm/protocol.json")["seeds"]:
        rec = Record(root / (split + "_mid") / str(seed))
        if (rec.folder / "index.json").exists():
            continue
        folder = root / split / str(seed)
        original = read(folder / "index.json")
        path = folder / "actors.safetensors"
        assert digest(path) == original["actors_sha"]
        parent = load(path)
        starts = {
            r["history"]: slice_net(parent, r["index"])
            for r in original["rows"]
            if r["source"] == "start"
        }
        baseline = {
            (r["history"], r["steps"]): r["index"]
            for r in original["rows"]
            if r["source"] in ("synthetic", "exact")
        }
        assert set(starts) == set(HISTORIES)
        if engine is None:
            tick = clock()
            if old:
                engine = sleep.Replay(starts["former"], GPU)
            else:
                specs, _, _ = plans(folder, False)
                engine = Parallel(stack([starts[r["history"]] for r in specs]), GPU)
            setup = clock() - tick
        torch.cuda.reset_peak_memory_stats()
        tick = clock()
        if old:
            path = OLD / f"notes-{seed}/notes.safetensors"
            assert digest(path) == original["notes_sha"]
            data = sleep.drills(starts["former"], None, load(path), seed, STEPS, GPU)
            target_s = clock() - tick
            for h in HISTORIES:
                tick = clock()
                engine.restart(starts[h])
                elapsed = 0
                for k in engine.run(data, checks=CHECKS):
                    elapsed += clock() - tick
                    key = {"seed": seed, "history": h, "source": "exact", "steps": k}
                    inspect(engine.net, key, parent, baseline, rec, elapsed)
                    if k == CHECKS[-1]:
                        break
                    tick = clock()
        else:
            specs, examples, sha = plans(folder, False)
            assert sha == original["notes_sha"]
            initial = stack([starts[r["history"]] for r in specs])
            teacher = load(root / f"prep/{seed}/teacher.safetensors")
            x, f = targets(teacher, seed)
            target_s = clock() - tick
            tick = clock()
            elapsed = 0
            for k in engine.practice(initial, examples, x, f, checks=CHECKS):
                elapsed += clock() - tick
                for i, row in enumerate(specs):
                    if row["source"] == "synthetic":
                        child = slice_net(engine.net, i)
                        inspect(
                            child, dict(**row, steps=k), parent, baseline, rec, elapsed
                        )
                if k == CHECKS[-1]:
                    break
                tick = clock()
        assert len(rec.models) == 8
        rec.finish(
            verified_steps=[CHECKS[0], CHECKS[-1]],
            parent_sha=original["actors_sha"],
            notes_sha=original["notes_sha"],
            setup_s=setup,
            target_s=target_s,
            peak_cuda=torch.cuda.max_memory_allocated(),
            batch_size=original.get("batch_size", 1),
        )
        print("Verified", split, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    init()
    for group in ("archived", "confirm"):
        run(args.out, group)
