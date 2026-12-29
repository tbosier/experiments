"""Use coast to choose a policy, then track uncommanded acceleration."""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
from approach import Approach
from flights import WORLDS, load_pilots, predict, run

GAINS = list(itertools.product((0, 8, 16), (0, 4, 8), (0, 4)))


class Pilot:
    def __init__(self, bank, slot, slow, gain, route, counter):
        self.bank, self.slot = bank, slot
        self.controller = Approach(slow)
        self.dx, self.dw, self.reserve = GAINS[gain]
        self.route = route
        self.counter = counter
        self.last = None
        self.spin = self.gust = 0.0

    def __call__(self, obs):
        _x, _y, vx, _vy, _a, w, l, r = obs.T
        if self.last is None:
            self.last = obs.copy(), np.zeros(len(obs), dtype=int)
            self.calm = None
            return self.last[1]
        previous, act = self.last
        side = (act == 1) * 1.0 - (act == 3) * 1.0
        angular = w - previous[:, 5] - 0.04 * side
        horiz = (
            vx
            - previous[:, 2]
            + 0.069 * np.sin(previous[:, 4]) * (act == 2)
            + 0.010 * side
        )
        if self.calm is None:
            # During the first coast, look for any lateral acceleration or torque.
            self.calm = (np.abs(horiz) + np.abs(angular)) < 0.001
            self.counter.append(int(self.calm.sum()))
        self.spin = 0.6 * self.spin + 0.4 * np.clip(angular, -0.02, 0.02)
        self.gust = 0.8 * self.gust + 0.2 * np.clip(horiz, -0.014, 0.014)
        state = obs.copy()
        flying = l + r == 0
        state[:, 2] += self.dx * self.gust * flying
        state[:, 5] += self.dw * self.spin * flying
        state[:, 3] -= self.reserve * np.abs(self.spin) * flying
        action = predict(self.bank, state, self.slot)
        if self.route:
            action = np.where(self.calm, self.controller(obs), action)
        self.last = obs.copy(), action
        return action


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("../adaptation/results"))
    p.add_argument("--first", type=Path, default=Path("approach.json"))
    p.add_argument("--out", type=Path, default=Path("runs/router.json"))
    a = p.parse_args()
    a.out.parent.mkdir(exist_ok=True, parents=True)
    if a.out.exists():
        raise FileExistsError(a.out)
    t = time.perf_counter()
    bank, h = load_pilots(a.root)
    old = json.loads(a.first.read_text())
    slot = int(old["pilot"].split("-")[-1]) - 41
    slow = int(old["control"].split("-")[-1])
    result = {
        "pilot": old["pilot"],
        "sequence": h,
        "control": old["control"],
        "grid": GAINS,
        "dev": {},
        "test": {},
    }

    def measure(name, split, gain=0, route=False):
        by_world = {}
        for i, world in enumerate(WORLDS):
            if split == "dev" and world not in ("wind", "both"):
                continue
            start = 94000000 + i * 10000
            counts = []

            def pilot(counts=counts):
                if name == "baseline":
                    return lambda obs: predict(bank, obs, slot)
                return Pilot(bank, slot, slow, gain, route, counts)

            by_world[world] = run(
                world,
                start if split == "dev" else start + 1000,
                48 if split == "dev" else 512,
                pilot,
            )
            by_world[world]["calm"] = sum(counts) if counts else None
        result[split][name] = by_world
        hits = [
            sum(row[1] == "land" for row in w["episodes"]) for w in by_world.values()
        ]
        print(
            split,
            name,
            hits,
            [c["calm"] for c in by_world.values()],
            round(time.perf_counter() - t, 1),
            flush=True,
        )
        return (
            sum(hits),
            min(hits),
            sum(row[3] for w in by_world.values() for row in w["episodes"]),
        )

    best = max(range(len(GAINS)), key=lambda i: measure(f"gain-{i}", "dev", i))
    result["gain"] = best
    measure("baseline", "test")
    measure("coast", "test")
    measure("route", "test", 0, True)
    measure("correct", "test", best)
    measure("both", "test", best, True)
    result["total_seconds"] = time.perf_counter() - t
    a.out.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
