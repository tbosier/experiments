"""Evaluate interventions on the old pilot and measure retention on both source drills."""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from connections import ROOT, SEEDS, SLICES, STARTS, archived
from lander_drills import Lesson
from lander_ppo import configure, envs, evaluate, model

CONDITIONS = (
    "initial",
    "intact",
    "cut_steering_to_throttle",
    "cut_throttle_to_steering",
    "cut_both",
    "rank1",
    "rank4",
    "rank8",
)
LESSONS = ("steering", "throttle")
LESSON_COUNT = 512


@torch.no_grad()
def intervention(seed, name):
    if name not in CONDITIONS:
        raise ValueError(name)
    actor = archived(seed, "combined" if name == "initial" else "policy")
    for i, sl in enumerate(SLICES):
        w = actor[2].weight[sl]
        if name == "cut_both" or name == CONDITIONS[i + 2]:
            w.zero_()
        elif name.startswith("rank"):
            r = int(name[4:])
            u, s, v = torch.linalg.svd(w.double(), full_matrices=False)
            w.copy_((u[:, :r] * s[:r]) @ v[:r])
    return actor


def collected(out, seed, arm):
    policy = model(64, 4)
    policy.load_state_dict(load_file(out / f"{arm}-{seed}.safetensors"))
    return policy


@torch.no_grad()
def original_task(agent, reference, seed, lesson):
    spec = json.loads((ROOT / "lander/curriculum.json").read_text())["proposal"][lesson]
    steering = lesson == "steering"
    columns = [0, 1, 3] if steering else [0, 2]
    course = Lesson(spec, steering, 909231 + seed, LESSON_COUNT)
    valid = np.ones(LESSON_COUNT, bool)
    returns = np.zeros(LESSON_COUNT)
    matches = 0
    states = 0
    # Agreement is on each tested policy's own visits to the source task.
    for _ in range(64):
        x = torch.from_numpy(course.obs)
        action = agent(x)[:, columns].argmax(1).numpy()
        baseline = reference(x)[:, columns].argmax(1).numpy()
        matches += int(((action == baseline) & valid).sum())
        states += valid.sum()
        reward, done, _ = course.step(action)
        returns += reward * valid
        valid &= ~done
        if not valid.any():
            break
    assert not valid.any()
    return returns, matches / states


def probe(out, seed):
    torch.set_num_threads(1)
    worlds = envs(20)
    scores = []
    for case in CONDITIONS:
        agent = intervention(seed, case)
        scores.append(evaluate(agent, worlds, STARTS))
    for e in worlds:
        e.close()
    data = np.stack(scores)
    print(
        seed,
        np.round(data[:, :, 0].mean(1), 1),
        np.round(data[:, :, 2].mean(1), 3),
        flush=True,
    )
    np.savez_compressed(out / f"probe-{seed}.npz", scores=data)
    return data


def retention(out):
    arms = ("initial", "full", "cross", "blocked", "cut_both")
    agents = []
    for seed in SEEDS:
        ref = intervention(seed, "initial")
        policies = [
            ref,
            *[collected(out, seed, a) for a in arms[1:4]],
            intervention(seed, "cut_both"),
        ]
        agents.append(
            [[original_task(a, ref, seed, task) for task in LESSONS] for a in policies]
        )
        if np.load(out / f"full-{seed}.npz")["exact"]:
            np.testing.assert_allclose(
                np.load(out / f"probe-{seed}.npz")["scores"][1],
                np.load(out / f"full-{seed}.npz")["final"],
                atol=1e-5,
            )
    returns = np.array([[[r for r, _ in agent] for agent in group] for group in agents])
    agreements = np.array(
        [[[q for _, q in agent] for agent in group] for group in agents]
    )
    np.savez_compressed(
        out / "retention.npz",
        returns=returns,
        agreement=agreements,
        arms=arms,
        lessons=LESSONS,
    )
    print("Mean drill returns", returns.mean((0, 3)), "agreement", agreements.mean(0))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--stage", choices=("probe", "retention", "both"), default="both")
    args = p.parse_args()
    configure()
    if args.stage != "retention":
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            jobs = [pool.submit(probe, args.out, s) for s in SEEDS]
            for job in jobs:
                job.result()
    if args.stage != "probe":
        retention(args.out)
