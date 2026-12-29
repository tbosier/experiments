"""Apply the unchanged four-action lookup to a second, unseen combination."""

import argparse
from pathlib import Path

import design as d
import numpy as np
import torch
from inflight import BUTTONS, fly, identities, pilot
from practice import FOLDER
from safetensors.torch import load_file
from worlds import SEEDS, active, clock, make, starts

import lander_ppo as ll
from sequence import parent


def run(root):
    ll.configure()
    assert torch.cuda.is_available()
    table = root / "calibration.safetensors"
    ref = load_file(table, device="cuda")
    assert d.sha(table) == d.read(root / "calibration.json")["sha"]
    mapping = identities(36)
    order = np.random.default_rng(636094).permutation(np.arange(36) % 6)
    mapping[:, 1:] = np.asarray(BUTTONS)[order]
    envs = [make("weak") for _ in range(36)]
    ids = starts("weak", "probe", 36)
    with active("weak"):
        for seed in SEEDS:
            path = root / str(seed) / "combination.json"
            if path.exists():
                continue
            source = parent(root, seed, "series", 3)
            policy = pilot(source)
            record = {"map": mapping.tolist(), "hash": d.sha(source), "seeds": ids}
            for mode in ("frozen", "probe", "infer", "oracle"):
                t = clock()
                trial, _ = fly(envs, ids, [policy], ref, mode, mapping)
                trial["seconds"] = clock() - t
                record[mode] = trial
            d.write(path, record)
            print(
                seed,
                sum(record["infer"]["correct"]),
                [
                    int(np.sum(np.array(record[m]["scores"])[:, 2]))
                    for m in ("frozen", "probe", "infer", "oracle")
                ],
                flush=True,
            )
    for e in envs:
        e.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=FOLDER)
    run(cli.parse_args().root)
