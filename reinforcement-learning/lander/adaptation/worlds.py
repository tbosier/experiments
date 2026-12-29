"""One Gymnasium Box2D driver, with independent repeatable episodes."""

import time
from contextlib import contextmanager

import gymnasium as gym
import landing
import numpy as np
import torch
from gymnasium.envs.box2d import lunar_lander as engine

import lander_ppo as ll
import lander_return as old

SEEDS = tuple(range(41, 47))
VISITS = ("gravity", "wind", "both")
TASKS = ("home", *VISITS, "weak")
GPU = torch.device("cuda")
NORMAL = engine.MAIN_ENGINE_POWER
BLOCK = 4096


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def starts(task, split, count):
    base = (
        84000000
        + TASKS.index(task) * 100000
        + 10000 * ("val", "test", "memory", "probe", "calibrate", "extra").index(split)
    )
    return list(range(base, base + count))


def make(task):
    assert task in TASKS
    return gym.make(
        "LunarLander-v3",
        gravity=-11.75 if task in ("gravity", "both") else -10.0,
        enable_wind=task in ("wind", "both"),
        wind_power=15.0,
        turbulence_power=1.5,
        disable_env_checker=True,
    )


@contextmanager
def active(task):
    # Gymnasium uses a module constant in its impulse computation.
    # Never interleave weak and normal engines in a batch.
    assert engine.MAIN_ENGINE_POWER == NORMAL
    if task == "weak":
        engine.MAIN_ENGINE_POWER = 0.82 * NORMAL
    try:
        yield
    finally:
        engine.MAIN_ENGINE_POWER = NORMAL


class World(landing.Observed):
    def __init__(self, seed, task):
        n = ll.TRAIN_ENVS
        assignments = [task] * n if task != "mix" else [VISITS[i % 3] for i in range(n)]
        self.items = [make(k) for k in assignments]
        self.base = (
            110000000
            + (seed - 41) * 10000000
            + (len(TASKS) if task == "mix" else TASKS.index(task)) * 1000000
        )
        self.episode = np.zeros(n, dtype=int)
        self.obs = np.stack([self.reset(i) for i in range(n)])

    def close(self):
        for w in self.items:
            w.close()


class Exams:
    def __init__(self):
        self.items = {}

    def score(self, actor, task, split, count):
        if task not in self.items:
            self.items[task] = [make(task) for _ in range(32)]
        assert engine.MAIN_ENGINE_POWER == (NORMAL * 0.82 if task == "weak" else NORMAL)
        return old.evaluate(actor, self.items[task], starts(task, split, count), GPU)

    def close(self):
        for pool in self.items.values():
            for env in pool:
                env.close()
