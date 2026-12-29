"""Exploratory one-update recording. Verify all original specialist snapshots."""

from pathlib import Path

import design as d
import numpy as np
import torch
from safetensors.numpy import load_file

import childhood as c
import lander_ppo as ll


def main(root):
    ll.configure()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    for kind in d.LEARNERS:
        trainers = {name: c.Drill(name, kind == "effect") for name in c.sim.LESSONS}
        for seed in d.SEEDS:
            original = root / str(seed) / ("drill_" + kind)
            scratch = Path("runs/fine") / str(seed) / kind
            scratch.mkdir(exist_ok=True, parents=True)
            arrays = {}
            for name, t in trainers.items():
                t.train(seed, scratch, interval=1)
                net = name + ".safetensors"
                previous = load_file(original / net)
                now = load_file(scratch / net)
                for k, v in previous.items():
                    np.testing.assert_array_equal(v, now[k][::4])
                with (
                    np.load(scratch / (name + ".npz")) as score,
                    np.load(original / (name + ".npz")) as old,
                ):
                    np.testing.assert_array_equal(score["scores"][::4], old["scores"])
                    arrays[name] = score["scores"]
            np.savez_compressed(original / "fine.npz", **arrays)
            print(kind, seed, "exact replay")


if __name__ == "__main__":
    main(Path("runs/main"))
