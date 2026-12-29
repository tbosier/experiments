"""Reload first-pass actors, check scores, and measure earlier skills at that point."""

import argparse
import json
from pathlib import Path

import numpy as np
from arena import now
from benchmark import TEST, Exam
from robot import configure
from safetensors.torch import load_file
from train import model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("runs/retention"))
    a = parser.parse_args()
    configure()
    actor = model(12)
    exam = Exam(actor, 512)
    a.out.mkdir(exist_ok=False, parents=True)
    start = now()
    deltas = []
    for study in ("short", "walk"):
        for path in sorted((a.root / study).glob("*/*/run.json")):
            spec = json.loads(path.read_text())
            if spec["task"] != "knee":
                continue
            seed = spec["seed"]
            ckpt = path.with_name(str(spec["charged"]) + ".safetensors")
            actor.load_state_dict(load_file(ckpt, device="cuda:0"))
            with np.load(path.with_name("episodes.npz")) as f:
                old = f["selected"]
            new = exam.score("knee", TEST + seed)
            level = exam.score("level", TEST + seed)
            mismatch = int((old[:, 4] != new[:, 4]).sum())
            deltas.append(mismatch)
            name = f"{seed}-{spec['name']}"
            np.savez(a.out / (name + ".npz"), knee=new, level=level)
            print(name, mismatch, float(level[:, 4].mean()), flush=True)
    log = {"seconds": now() - start, "pairs": len(deltas), "disagreements": sum(deltas)}
    print(log)
    (a.out / "check.json").write_text(json.dumps(log) + "\n")


if __name__ == "__main__":
    main()
