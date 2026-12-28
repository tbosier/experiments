"""Run the saved two-task agent without lookup, the planner, or either teacher."""

import argparse
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

PATH = Path(__file__).resolve().parent.parent / "relay/sleep/agent.safetensors"


def scores(agent, task, x):
    x = np.asarray(x, dtype=np.float32)
    if x.shape[-1:] != (8,) or not np.isfinite(x).all() or task not in ("land", "fly"):
        raise ValueError("Supply a task and eight finite observations")
    cue = np.full((*x.shape[:-1], 1), 2 if task == "fly" else 0, np.float32)
    z = np.concatenate([x, cue], axis=-1)
    for i in range(3):
        z = z @ agent[f"w{i}"] + agent[f"b{i}"].reshape(-1)
        if i != 2:
            z = np.tanh(z)
    return (
        z[..., :4]
        if task == "land"
        else np.stack([np.zeros_like(z[..., 4]), z[..., 4]], axis=-1)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["land", "fly"])
    p.add_argument("state", type=float, nargs=8)
    p.add_argument("--agent", type=Path, default=PATH)
    args = p.parse_args()
    names = (
        ["coast", "pulse"] if args.task == "fly" else ["idle", "left", "main", "right"]
    )
    z = scores(load_file(str(args.agent)), args.task, args.state)
    print(names[z.argmax()], z)
