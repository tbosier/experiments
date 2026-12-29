"""Freeze the tuned correction and try it on every pilot and fresh flights."""

import argparse
import json
import time
from pathlib import Path

from flights import SEEDS, WORLDS, load_pilots, predict, run
from router import GAINS, Pilot


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("../adaptation/results"))
    p.add_argument("--first", type=Path, default=Path("router.json"))
    p.add_argument("--out", type=Path, default=Path("runs/replicate.json"))
    a = p.parse_args()
    a.out.parent.mkdir(exist_ok=True, parents=True)
    if a.out.exists():
        raise FileExistsError(a.out)
    t = time.perf_counter()
    bank, h = load_pilots(a.root)
    old = json.loads(a.first.read_text())
    assert old["sequence"] == h
    slow = int(old["control"].split("-")[-1])
    gain = old["gain"]
    result = {"sequence": h, "gains": GAINS[gain], "test": {}}
    for slot, seed in enumerate(SEEDS):
        for mode in ("baseline", "coast", "correct"):

            def policy(idx=slot, mode=mode):
                if mode == "baseline":
                    return lambda obs: predict(bank, obs, slot=idx)
                return Pilot(
                    bank, idx, slow, gain if mode == "correct" else 0, False, []
                )

            scores = {
                w: run(w, 95000000 + i * 10000, 256, policy)
                for i, w in enumerate(WORLDS)
            }
            result["test"][f"{mode}-{seed}"] = scores
            hits = [
                sum(row[1] == "land" for row in w["episodes"]) for w in scores.values()
            ]
            print(seed, mode, hits, round(time.perf_counter() - t, 1), flush=True)
    result["total_seconds"] = time.perf_counter() - t
    a.out.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
