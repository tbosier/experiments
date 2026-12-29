"""Test the early signal on new controls students and new real landing starts."""

import argparse
from pathlib import Path

import design as d
import numpy as np
import torch

import childhood as c
import lander_ppo as ll
import lander_return as back

SEEDS = tuple(range(1901, 1917))
STARTS = list(range(9734901, 9734951))


def main(root):
    ll.configure()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    trainers = {
        (name, method): c.Drill(name, method == "effect")
        for name in c.sim.LESSONS
        for method in d.LEARNERS
    }
    worlds = ll.envs(25)
    for i, seed in enumerate(SEEDS):
        for method in d.LEARNERS[:: 1 if i % 2 == 0 else -1]:
            folder = root / str(seed) / method
            folder.mkdir(exist_ok=True, parents=True)
            record = folder / "result.json"
            if record.exists():
                data = d.read(record)
                for k, h in data["files"].items():
                    assert d.sha(folder / k) == h
                continue
            for name in c.sim.LESSONS:
                trainers[name, method].train(seed, folder)
            tests = {}
            for i_check, label in ((3, "half"), (6, "full")):
                model, _ = c.combine(folder, i_check)
                tests[label] = back.evaluate(
                    model, worlds, STARTS, torch.device("cuda")
                ).tolist()
            files = {
                p.name: d.sha(p)
                for p in sorted(folder.iterdir())
                if p.suffix in (".npz", ".safetensors")
            }
            d.write(
                record,
                {
                    "seed": seed,
                    "method": method,
                    "starts": STARTS,
                    "files": files,
                    "tests": tests,
                },
            )
            print(
                seed,
                method,
                [np.mean(x, axis=0)[2] for x in tests.values()],
                flush=True,
            )
    for env in worlds:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/main/holdout"))
    main(parser.parse_args().root)
