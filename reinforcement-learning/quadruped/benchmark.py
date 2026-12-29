"""Paired learning and transfer trials. No CPU fallback."""

import argparse
import json
import platform
import time
from pathlib import Path

import mujoco
import mujoco_warp
import numpy as np
import safetensors
import torch
import warp
from arena import LENGTH, Arena, now
from robot import configure
from safetensors.torch import load_file, save_file
from train import Agent, B, capture

SEEDS = range(51, 57)
SOURCES = ("plain", "level", "mixed")
TARGETS = ("scratch", "from_level", "from_mixed")
EXAMS = ("level", "slick", "hill", "load", "knee", "right")
VAL, TEST = 992000, 993000


def transforms(d):
    joints = torch.eye(12, device=d).view(4, 3, 12)[[1, 0, 3, 2]].reshape(12, 12)
    joints[::3] *= -1
    # Translational velocity, angular pseudovector, up, heading, height.
    body = torch.diag(
        torch.tensor([1.0, -1, 1, -1, 1, -1, 1, -1, 1, 1, -1, 1, 1], device=d)
    )
    transform = torch.block_diag(body, joints, joints, joints, -torch.eye(2, device=d))
    return transform, joints


def mirror(weights):
    """Fold reflection across the sagittal plane into the two outer layers."""
    transform, joints = transforms(weights["0.weight"].device)
    return {
        **weights,
        "0.weight": weights["0.weight"] @ transform,
        "4.weight": joints @ weights["4.weight"],
        "4.bias": joints @ weights["4.bias"],
    }


class Exam:
    """Replay one policy and physics step on a fixed-size test batch."""

    @torch.no_grad()
    def __init__(self, actor, size):
        e = self.env = Arena(size, loads=(0, 3))
        self.graph = {}
        for course in ("level", "load"):
            e.course(course)
            e.restart(19, False)
            self.graph[e.load], _ = capture(
                lambda: e.advance(actor(e.observation()).tanh())
            )

    @torch.no_grad()
    def score(self, task, seed):
        e = self.env
        e.course(task)
        e.restart(seed, False)
        g = self.graph[e.load]
        for _ in range(LENGTH):
            g.replay()
        e.check()
        return e.outcomes().cpu().numpy()


def trial(agent, validation, test, root, seed, name, lesson=96):
    target = name in TARGETS
    task = "knee" if target else ("mixed" if name == "mixed" else "level")
    schedule = 160 if target else 96
    budget = 160 if target else lesson
    dest = root / str(seed) / name
    dest.mkdir(parents=True, exist_ok=False)
    prior = name.removeprefix("from_") if name.startswith("from_") else None
    initial = (
        load_file(dest.parent / prior / f"{lesson}.safetensors", device="cuda:0")
        if prior
        else None
    )
    agent.start(seed + 100 if target else seed, task, initial)
    agent.arena.rhythm.fill_(float(name != "plain"))
    checks, learning, tests = [], [], {}
    seconds = 0.0
    first = None
    for n in range(0, budget + 1, 16):
        if n:
            begin = now()
            metrics = torch.stack(
                [agent.update(i / schedule) for i in range(n - 16, n)]
            )
            seconds += now() - begin
            agent.arena.check()
            if not torch.isfinite(metrics).all().item():
                raise RuntimeError("non-finite update")
            learning += metrics.cpu().tolist()
        begin = now()
        primary = "knee" if target else "level"
        val = validation.score(primary, VAL + seed)
        check_time = now() - begin
        passed = int(val[:, 4].sum())
        checks.append(
            {
                "n": n,
                "seconds": seconds,
                "validation": check_time,
                "passed": passed,
                "fall": int(val[:, 1].sum()),
                "limits": int(agent.arena.bad.bool().sum()),
            }
        )
        if first is None and passed >= 0.9 * len(val):
            first = n
        if n in (0, 32, first, budget):
            save_file(agent.actor.state_dict(), dest / f"{n}.safetensors")
    charged = budget if first is None else first
    for k in EXAMS:
        tests[k] = test.score(k, TEST + seed)
    if target:
        state = agent.actor.state_dict()
        reflected = mirror(state)
        assert all(torch.equal(v, mirror(reflected)[k]) for k, v in state.items())
        agent.actor.load_state_dict(reflected)
        tests["reflected"] = test.score("right", TEST + seed)
    if charged == budget:
        tests["selected"] = tests[primary]
    else:
        agent.actor.load_state_dict(
            load_file(dest / f"{charged}.safetensors", device="cuda:0")
        )
        tests["selected"] = test.score(primary, TEST + seed)
    np.savez(dest / "episodes.npz", **tests)
    info = {
        "seed": seed,
        "name": name,
        "prior": prior,
        "task": task,
        "budget": budget,
        "first": first,
        "charged": charged,
        "steps_per_update": B,
        "checks": checks,
        "learning": learning,
    }
    (dest / "run.json").write_text(json.dumps(info) + "\n")
    print(
        seed,
        name,
        first,
        round(seconds, 3),
        {k: round(float(v[:, 4].mean()), 3) for k, v in tests.items()},
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    parser.add_argument("--short", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    args.seeds = args.seeds or list(range(61, 67) if args.short else SEEDS)
    args.out = args.out or Path("runs/short" if args.short else "runs/walk")
    groups = (
        (("mixed",), ("scratch", "from_mixed")) if args.short else (SOURCES, TARGETS)
    )
    start = time.perf_counter()
    configure()
    a = Agent()
    validation, test = Exam(a.actor, 256), Exam(a.actor, 512)
    info = {
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "mujoco": mujoco.__version__,
        "mw": mujoco_warp.__version__,
        "warp": warp.__version__,
        "safetensors": safetensors.__version__,
        "parameters": sum(p.numel() for p in a.actor.parameters()),
        "setup": now() - start,
        "seeds": args.seeds,
    }
    print(info, flush=True)
    args.out.mkdir(exist_ok=False, parents=True)
    for seed in args.seeds:
        for group in groups:
            i = seed % len(group)
            for name in group[i:] + group[:i]:
                trial(
                    a, validation, test, args.out, seed, name, 32 if args.short else 96
                )
    info["total"] = now() - start
    info["peak_bytes"] = torch.cuda.max_memory_allocated()
    (args.out / "system.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)


if __name__ == "__main__":
    main()
