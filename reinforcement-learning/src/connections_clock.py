"""Measure the time to stop training single LunarLander agents at qualification."""

import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from connections import ARMS, SEEDS, UPDATE, archived, restrict
from lander_drills import teach
from lander_ppo import (
    BUDGET,
    EVAL_SEEDS,
    PPO,
    PRE_STEPS,
    STRIDE,
    TRAIN_ENVS,
    Lander,
    configure,
    envs,
    evaluate,
    model,
)

METHODS = ("scratch", *ARMS)


def until(seed, method, prior):
    torch.manual_seed(seed)
    actor = model(64, 4)
    critic = model(64, 1)
    cap = BUDGET
    if method != "scratch":
        actor.load_state_dict(prior.state_dict())
        restrict(actor, method)
        cap -= PRE_STEPS
    agent = PPO(actor, critic, seed + 1984)
    world = Lander(seed, TRAIN_ENVS)
    trials = envs(len(EVAL_SEEDS))
    elapsed = 0.0
    previous = False
    qualified = False
    start = time.perf_counter()
    for moves in range(0, cap + 1, UPDATE):
        if moves % STRIDE == 0:
            good = evaluate(actor, trials, EVAL_SEEDS)[:, 0].mean() >= 200
            if good and previous:
                qualified = True
                break
            previous = good
        if moves == cap:
            break
        tick = time.perf_counter()
        batch = agent.rollout(world, 256, 0.995, 0.97)
        agent.train(batch, lr=0.0007 * (1 - 0.75 * moves / BUDGET), entropy=0.006)
        elapsed += time.perf_counter() - tick
    wall = time.perf_counter() - start
    for item in world.items + trials:
        item.close()
    return moves, elapsed, wall, qualified


def run(out):
    configure()
    # Warm up Adam and simulator libraries. Rotate the order of the four tests.
    tmp = model(64, 4)
    PPO(tmp, model(64, 1), 101)
    warm = envs(1)
    warm[0].reset(seed=88)
    warm[0].close()
    for i, s in enumerate(SEEDS):
        with tempfile.TemporaryDirectory() as folder:
            tick = time.perf_counter()
            prior = teach(s, Path(folder), model, PPO)
            prep = time.perf_counter() - tick
        saved = archived(s, "combined")
        exact = all(
            torch.equal(p, q)
            for p, q in zip(prior.parameters(), saved.parameters(), strict=True)
        )
        # Keep the common starting point across systems even if the lessons vary.
        order = np.roll(np.arange(len(METHODS)), i)
        times = np.empty((len(METHODS), 4))
        for j in order:
            times[j] = until(s, METHODS[j], saved)
        print(
            s,
            "lessons",
            round(prep, 2),
            "exact",
            exact,
            "time",
            times[:, 1].round(2),
            "moves",
            times[:, 0],
            flush=True,
        )
        np.savez_compressed(
            out / f"clock-{s}.npz",
            arms=METHODS,
            order=order,
            prep=prep,
            exact=exact,
            timing=times,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
