"""Package actual simulator poses into the offline replay."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=here / "results" / "double")
    p.add_argument("--out", type=Path, default=here / "runs" / "walk.html")
    args = p.parse_args()
    methods = ("probe", "infer", "original", "single", "known_probe")
    with np.load(args.root / "trace.npz") as trace:
        poses = {
            m: trace["60_" + m][:, 2, :].astype(float).round(6).tolist()
            for m in methods
        }
    hits = {m: 0 for m in methods}
    for seed in range(51, 57):
        with np.load(args.root / f"{seed}.npz") as tests:
            for m in methods:
                hits[m] += int(tests["60_" + m][:, 2, 4].sum())
    for frames in poses.values():
        assert len(frames) == 251
    data = json.dumps(
        {"poses": poses, "hits": hits}, separators=(",", ":"), allow_nan=False
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        (here / "replay.html").read_text().replace("/*SIMULATION*/null", data)
    )


if __name__ == "__main__":
    main()
