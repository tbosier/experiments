"""Follow-up with fresh starts. Vary how early we slow down."""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
from flights import WORLDS, load_pilots, predict, run

# Horizontal feedback gain, maximum descent, braking overhead, angular damping.
GRID = list(itertools.product([0.45, 0.75], [0.25, 0.40], [0.0, 0.22], [0.45, 0.80]))
MIX = [(v, h) for v in (0.0, 0.04, 0.08, 0.12) for h in (0.0, 0.12, 0.24)]


class Approach:
    def __init__(self, setting):
        self.gain, self.max_speed, self.margin, self.damp = GRID[setting]

    def __call__(self, obs):
        x, y, vx, vy, theta, spin, l, r = obs.T
        tilt = np.clip(0.85 * x + self.gain * vx, -0.48, 0.48) * np.clip(
            0.18 + 5 * y, 0, 1
        )
        steer = tilt - theta - self.damp * spin
        # Brake earlier when tilted or drifting fast. Fade extra braking near the floor.
        target = np.minimum(0.055 + 0.48 * y, self.max_speed)
        reserve = self.margin * (np.abs(theta) + np.abs(vx)) * np.clip(4 * y, 0, 1)
        brake = -np.maximum(target - reserve, 0.055) - vy
        action = np.where(
            2.4 * brake > np.maximum(0, np.abs(steer) - 0.06),
            2,
            np.where(np.abs(steer) > 0.06, np.where(steer > 0, 1, 3), 0),
        )
        action[l + r > 0] = 0
        return action


def adjust(bank, slot, setting, obs):
    margin, angular = MIX[setting]
    state = obs.copy()
    # Leave the final touchdown behavior alone.
    air = np.clip(6 * obs[:, 1], 0, 1) * (obs[:, 6:].sum(1) == 0)
    state[:, 3] -= air * margin
    state[:, 4] += air * angular * obs[:, 5]
    return predict(bank, state, slot)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("../adaptation/results"))
    p.add_argument("--first", type=Path, default=Path("flights.json"))
    p.add_argument("--out", type=Path, default=Path("runs/approach.json"))
    a = p.parse_args()
    a.out.parent.mkdir(exist_ok=True, parents=True)
    if a.out.exists():
        raise FileExistsError(a.out)
    t = time.perf_counter()
    bank, h = load_pilots(a.root)
    old = json.loads(a.first.read_text())
    assert old["sequence"] == h
    slot = int(old["pilot"].split("-")[-1]) - 41
    result = {"pilot": old["pilot"], "grid": GRID, "mix": MIX, "dev": {}, "test": {}}

    def measure(name, method, split):
        by_world = {}
        for i, world in enumerate(WORLDS):
            start = 93000000 + i * 10000
            by_world[world] = run(
                world,
                start if split == "dev" else start + 1000,
                24 if split == "dev" else 256,
                method,
            )
        result[split][name] = by_world
        hits = [
            sum(row[1] == "land" for row in w["episodes"]) for w in by_world.values()
        ]
        print(split, name, hits, round(time.perf_counter() - t, 1), flush=True)
        return (
            sum(hits),
            min(hits),
            sum(row[3] for w in by_world.values() for row in w["episodes"]),
        )

    controllers = {f"slow-{i}": (lambda i=i: Approach(i)) for i in range(len(GRID))}
    aides = {
        f"adjust-{i}": (lambda i=i: lambda obs: adjust(bank, slot, i, obs))
        for i in range(len(MIX))
    }
    for key, pool in (("control", controllers), ("adjust", aides)):
        result[key] = max(pool, key=lambda name: measure(name, pool[name], "dev"))
    methods = {
        "original": aides["adjust-0"],
        "slow": controllers[result["control"]],
        "adjusted": aides[result["adjust"]],
    }
    for name, method in methods.items():
        measure(name, method, "test")
    result["total_seconds"] = time.perf_counter() - t
    a.out.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
