"""Test whether the Boolean agent generalizes beyond the trained formula entries."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiment import section
from learner import extract_reader, initial, pretrain, quiz, sync
from tasks import TRUTH


def run(root, device):
    cfg = SimpleNamespace(**json.loads((root / "run.json").read_text())["config"])
    n = cfg.seeds
    base = initial(range(cfg.first, cfg.first + n), device)
    start = sync(device)
    seen, novel, accuracy = [], [], []
    for flags in range(4):
        # Each fold omits one combination of the two NOT flags, across every
        # operator and both values of each proposition. Restart from random weights.
        test = ((np.arange(64) >> 2) & 3) == flags
        policies, _ = pretrain(base, cfg, device, ~test)
        logic = section(policies, 2, n)
        seen.append(quiz(logic, cfg, device, allowed=~test)[0, 1])
        novel.append(quiz(logic, cfg, device, allowed=test)[0, 1])
        predictions = extract_reader(logic, device)
        accuracy.append((predictions[:, test] == TRUTH[test]).mean(1))
        print(
            f"Omitted NOT flags {flags:02b} | seen {seen[-1].mean():.2%} | "
            f"held out {novel[-1].mean():.2%} | "
            f"individual truth accuracy {accuracy[-1].mean():.2%}",
            flush=True,
        )
    np.savez_compressed(
        root / "holdout.npz",
        seen=seen,
        novel=novel,
        reader=accuracy,
        seconds=sync(device) - start,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = p.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(4)
    run(args.run, torch.device(args.device))
