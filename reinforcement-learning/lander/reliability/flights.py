"""One serial Box2D driver and NumPy inference over existing actors."""

import argparse
import hashlib
import itertools
import json
import platform
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium.envs.box2d import lunar_lander as engine
from safetensors.numpy import load_file

WORLDS = ("home", "gravity", "wind", "both", "weak")
SEEDS = range(41, 47)
FLIP = np.array([-1, 1, -1, 1, -1, -1, 1, 1], dtype=np.float32)
BATCH = 32
GRID = list(itertools.product([1.0, 1.6], [0.55, 0.85], [0.0, 22.0, 42.0]))
NORMAL = engine.MAIN_ENGINE_POWER


def load_pilots(root, scratch=False):
    pilots, hashes = [], []
    for seed in SEEDS:
        folder = root / str(seed)
        if scratch:
            folder = folder / "weak" / "scratch"
            details = json.loads((folder / "result.json").read_text())
            n = (
                details["selected"]
                if details["selected"] is not None
                else details["limit"]
            )
        else:
            folder = folder / "both" / "series"
            n = 8
        path = folder / f"actor-{n}.safetensors"
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
        pilots.append(load_file(path))
    return [
        (
            np.stack([p[f"{i}.weight"].T for p in pilots]),
            np.stack([p[f"{i}.bias"] for p in pilots])[:, None, :],
        )
        for i in (0, 2, 4)
    ], hashes


def predict(bank, obs, slot=None, reflect=False, coast=False):
    x = obs
    if reflect:
        flipped = obs * FLIP
        flipped[:, 6:] = obs[:, [7, 6]]
        x = np.concatenate((obs, flipped))
    for i, (w, b) in enumerate(bank):
        if slot is not None:
            w, b = w[slot : slot + 1], b[slot : slot + 1]
        x = x @ w + b
        if i < 2:
            np.tanh(x, out=x)
    scores = x.mean(axis=0)
    if reflect:
        scores = scores[: len(obs)] + scores[len(obs) :, [0, 3, 2, 1]]
    action = scores.argmax(1)
    if coast:
        action[obs[:, 6:].any(1)] = 0
    return action


class Guidance:
    """A hand-coded alternative using only the eight observations and last action."""

    def __init__(self, setting):
        self.pos, self.brake, self.drift = GRID[setting]
        self.prev = None
        self.wind = 0.0

    def __call__(self, obs):
        x, y, vx, vy, theta, spin, l, r = obs.T
        if self.prev is not None:
            v, a, u = self.prev
            # Approximate lateral impulse of the last command in observation units.
            delta = (
                (vx - v)
                + 0.069 * np.sin(a) * (u == 2)
                + 0.010 * ((u == 1) * 1.0 - (u == 3) * 1.0)
            )
            self.wind = 0.88 * self.wind + 0.12 * np.clip(delta, -0.016, 0.016)
        offset = np.abs(x)
        tilt = np.clip(self.pos * x + 1.35 * vx + self.drift * self.wind, -0.55, 0.55)
        tilt *= np.clip(0.12 + 5.5 * y, 0, 1)
        rotate = tilt - theta - 0.78 * spin
        target = np.clip(0.065 + self.brake * y - 0.65 * offset, -0.14, 0.55)
        fire = -(vy + target)
        steer = np.where(rotate > 0, 1, 3)
        action = np.where(
            fire * 2.5 > np.maximum(0, np.abs(rotate) - 0.065),
            2,
            np.where(np.abs(rotate) > 0.065, steer, 0),
        )
        action[(l + r) > 0] = 0
        self.prev = (vx.copy(), theta.copy(), action)
        return action


def make(kind):
    return gym.make(
        "LunarLander-v3",
        gravity=-11.75 if kind in ("gravity", "both") else -10.0,
        enable_wind=kind in ("wind", "both"),
        wind_power=15.0,
        turbulence_power=1.5,
        disable_env_checker=True,
    )


def run(kind, first, count, policy):
    """Action sequences stop independently. Inactive batch slots are ignored."""
    rows = []
    t = time.perf_counter()
    envs = [make(kind) for _ in range(min(BATCH, count))]
    try:
        if kind == "weak":
            engine.MAIN_ENGINE_POWER = NORMAL * 0.82
        for offset in range(0, count, BATCH):
            act = policy()
            seeds = range(first + offset, first + min(count, offset + BATCH))
            obs = np.stack(
                [
                    e.reset(seed=s)[0]
                    for e, s in zip(envs[: len(seeds)], seeds, strict=True)
                ]
            )
            alive = list(range(len(obs)))
            reward = np.zeros(len(obs))
            for step in range(1, 1001):
                decisions = act(obs)
                left = []
                for j in alive:
                    env = envs[j]
                    obs[j], r, term, trunc, _ = env.step(int(decisions[j]))
                    reward[j] += r
                    if not (term or trunc):
                        left.append(j)
                        continue
                    x = float(obs[j, 0])
                    if term and r == 100:
                        result = "land"
                    elif term and env.unwrapped.game_over:
                        result = "impact"
                    elif term and abs(x) >= 1:
                        result = "escape"
                    elif trunc and not term:
                        result = "timeout"
                    else:
                        raise AssertionError((term, r, trunc, x))
                    rows.append(
                        [
                            seeds[j],
                            result,
                            step,
                            round(float(reward[j]), 5),
                            round(x, 6),
                        ]
                    )
                alive = left
                if not alive:
                    break
            assert not alive
    finally:
        engine.MAIN_ENGINE_POWER = NORMAL
        for e in envs:
            e.close()
    assert len(rows) == count
    return {"seconds": time.perf_counter() - t, "episodes": sorted(rows)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("../adaptation/results"))
    p.add_argument("--out", type=Path, default=Path("runs/flights.json"))
    a = p.parse_args()
    a.out.parent.mkdir(exist_ok=True, parents=True)
    if a.out.exists():
        raise FileExistsError(a.out)
    t = time.perf_counter()
    bank, h = load_pilots(a.root)
    base, s = load_pilots(a.root, True)
    result = {
        "sequence": h,
        "scratch": s,
        "machine": platform.machine(),
        "os": platform.system(),
        "gym": gym.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "grid": GRID,
        "dev": {},
        "test": {},
    }

    def measure(name, method, split):
        by_world = {}
        for i, world in enumerate(WORLDS):
            if name.startswith("scratch") and world != "weak":
                continue
            start = 92000000 + i * 10000
            by_world[world] = run(
                world,
                start if split == "dev" else start + 1000,
                16 if split == "dev" else 128,
                method,
            )
        result[split][name] = by_world
        hits = [
            sum(row[1] == "land" for row in w["episodes"]) for w in by_world.values()
        ]
        print(split, name, hits, round(time.perf_counter() - t, 1), flush=True)
        return (
            min(hits),
            sum(hits),
            sum(row[3] for w in by_world.values() for row in w["episodes"]),
        )

    models = {
        f"pilot-{s}": (lambda i=i: lambda obs: predict(bank, obs, slot=i))
        for i, s in enumerate(SEEDS)
    }
    controls = {f"feedback-{i}": (lambda i=i: Guidance(i)) for i in range(len(GRID))}
    winner = max(models, key=lambda name: measure(name, models[name], "dev"))
    guidance = max(controls, key=lambda name: measure(name, controls[name], "dev"))
    result.update(pilot=winner, feedback=guidance)
    models.update(
        {
            "mean": lambda: lambda obs: predict(bank, obs),
            "mirror-41": lambda: lambda obs: predict(bank, obs, 0, True),
            "mirror-mean": lambda: lambda obs: predict(bank, obs, None, True),
            "coast-mean": lambda: lambda obs: predict(bank, obs, None, False, True),
            "coast-mirror-mean": lambda: (
                lambda obs: predict(bank, obs, None, True, True)
            ),
            guidance: controls[guidance],
        }
    )
    for i, seed in enumerate(SEEDS):
        models[f"scratch-{seed}"] = lambda i=i: lambda obs: predict(base, obs, slot=i)
    for name, method in models.items():
        measure(name, method, "test")
    result["total_seconds"] = time.perf_counter() - t
    a.out.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
