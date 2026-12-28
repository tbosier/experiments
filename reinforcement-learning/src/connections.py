"""Which links between the two LunarLander specialists actually matter?"""

import argparse
import concurrent.futures
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from lander_ppo import (
    BUDGET,
    EVAL_SEEDS,
    PPO,
    PRE_STEPS,
    ROOT,
    STRIDE,
    TRAIN_ENVS,
    Lander,
    configure,
    envs,
    evaluate,
    model,
)

BLOCK = 32
FULL_STEPS = BUDGET - PRE_STEPS
UPDATE = 256 * TRAIN_ENVS
SEEDS = list(range(41, 53))
STARTS = list(range(1581000, 1581100))
ARMS = ("full", "cross", "blocked")
DIRECTIONS = ("steering_to_throttle", "throttle_to_steering")
# Linear weights use (receiving unit, sending unit).
SLICES = (
    (slice(BLOCK, None), slice(None, BLOCK)),
    (slice(None, BLOCK), slice(BLOCK, None)),
)
METRICS = (
    "norm",
    "stable_rank",
    "entropy_rank",
    "rank90",
    "rank95",
    "rank99",
    "top_share",
)


def archived(seed, name):
    net = model(64, 4)
    net.load_state_dict(
        load_file(ROOT / f"lander/skills/skills-{seed}/{name}.safetensors")
    )
    return net


def spectrum(matrix):
    s = np.linalg.svd(np.asarray(matrix, dtype=np.float64), compute_uv=False)
    if not s[0]:
        return np.zeros(len(METRICS))
    energies = s**2
    p = s[s > 0] / s.sum()
    frac = energies.cumsum() / energies.sum()
    return np.array(
        [
            np.linalg.norm(s),
            energies.sum() / energies[0],
            np.exp(-(p * np.log(p)).sum()),
            *(np.searchsorted(frac, a) + 1 for a in (0.90, 0.95, 0.99)),
            frac[0],
        ]
    )


def metrics(actor):
    w = actor[2].weight.detach().cpu().numpy()
    return np.stack([spectrum(w[sl]) for sl in SLICES])


def restrict(actor, arm):
    """Apply before PPO so excluded actor gradients never enter the clipping norm."""
    if arm not in ARMS:
        raise ValueError(arm)
    if arm == "full":
        return
    w = actor[2].weight
    mask = torch.zeros_like(w)
    for sl in SLICES:
        mask[sl] = 1
    if arm == "cross":
        for param in actor.parameters():
            param.requires_grad_(param is w)
    else:
        mask = 1 - mask
    w.register_hook(lambda gradient: gradient * mask)


def check_frozen(actor, initial, arm):
    if arm == "full":
        return
    for key, param in actor.state_dict().items():
        changed = param != initial[key]
        if key == "2.weight":
            for sl in SLICES:
                if arm == "blocked":
                    assert not changed[sl].any()
                else:
                    changed[sl] = False
        if arm == "cross":
            assert not changed.any(), key


def fit(out, seed, arm):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    actor = model(64, 4)
    critic = model(64, 1)
    path = ROOT / f"lander/skills/skills-{seed}"
    initial = load_file(path / "combined.safetensors")
    actor.load_state_dict(initial)
    assert not metrics(actor).any()
    restrict(actor, arm)
    agent = PPO(actor, critic, seed + 1984)
    world = Lander(seed, TRAIN_ENVS)
    trials = envs(len(EVAL_SEEDS))
    curve = []
    ranks = []
    elapsed = 0.0
    for progress in range(0, FULL_STEPS + 1, UPDATE):
        ranks.append(metrics(actor))
        if progress % STRIDE == 0:
            curve.append(evaluate(actor, trials, EVAL_SEEDS))
        if progress == FULL_STEPS:
            break
        start = time.perf_counter()
        batch = agent.rollout(world, 256, 0.995, 0.97)
        agent.train(batch, lr=0.0007 * (1 - 0.75 * progress / BUDGET), entropy=0.006)
        elapsed += time.perf_counter() - start
    check_frozen(actor, initial, arm)
    exact = False
    if arm == "full":
        saved = load_file(path / "policy.safetensors")
        exact = all(torch.equal(p, saved[k]) for k, p in actor.state_dict().items())
    final = evaluate(actor, trials, STARTS)
    for item in world.items + trials:
        item.close()
    save_file(actor.state_dict(), out / f"{arm}-{seed}.safetensors")
    np.savez_compressed(
        out / f"{arm}-{seed}.npz",
        ranks=ranks,
        validation=curve,
        final=final,
        seconds=elapsed,
        exact=exact,
    )
    print(
        arm,
        seed,
        "mean",
        round(final[:, 0].mean(), 2),
        "land",
        round(final[:, 2].mean(), 2),
        "seconds",
        round(elapsed, 1),
        "archive match",
        exact if arm == "full" else "n/a",
        flush=True,
    )


def run(out, workers):
    configure()
    out.mkdir(exist_ok=False, parents=True)
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork")
    ) as executor:
        for arm in ARMS:
            jobs = [executor.submit(fit, out, s, arm) for s in SEEDS]
            for job in jobs:
                job.result()
    meta = {
        "arms": ARMS,
        "directions": DIRECTIONS,
        "seeds": SEEDS,
        "test": STARTS,
        "validation": EVAL_SEEDS,
        "steps": FULL_STEPS,
        "steps_per_update": UPDATE,
        "validation_stride": STRIDE,
        "metrics": METRICS,
        "torch": torch.__version__,
    }
    (out / "training.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.out, args.workers)
