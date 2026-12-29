"""Paired replay of existing actors in the original CUDA arena."""

import hashlib
import platform
import time
from pathlib import Path

import mujoco
import mujoco_warp
import numpy as np
import safetensors
import torch
import warp
from arena import GPU, LENGTH, Arena, now
from benchmark import SEEDS
from robot import configure
from safetensors.torch import load_file
from torch import nn
from train import capture, model

ROOT = Path(__file__).resolve().parent
ACTORS = {
    s: ROOT.parent / f"results/walk/{s}/from_mixed/160.safetensors" for s in SEEDS
}
SCENES = ("healthy", "left_off", "right_off", "left_25", "right_25", "shove")
STREAMS = {"fit": 1301000, "calibrate": 1302000, "test": 1303000}
ONSET = (20, 165)
FRAME = 0.020
EXTRA_SHOVE = 0.65
D = 86


def signature(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def begin():
    start = time.perf_counter()
    configure()
    torch.manual_seed(341623)
    return start, {
        "gpu": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "mujoco": mujoco.__version__,
        "mujoco_warp": mujoco_warp.__version__,
        "warp": warp.__version__,
        "safetensors": safetensors.__version__,
        "actors": [[s, p.stat().st_size, signature(p)] for s, p in ACTORS.items()],
    }


def detector():
    return nn.Sequential(
        nn.Linear(D, 96), nn.ELU(), nn.Linear(96, 48), nn.ELU(), nn.Linear(48, 3)
    ).to(GPU)


def features(x, a, after):
    # Proprioception and action only. Exclude phase and the previous command.
    before = x[:, :37]
    return torch.cat([before, a, after[:, :37] - before], 1)


class Replay:
    def __init__(self, stream, starts):
        self.stream = stream
        self.starts = starts
        self.groups = len(SCENES) if stream == "test" else 3
        self.e = e = Arena(starts * self.groups)
        self.actor = model(12)
        self.side = e.i % self.groups
        self.onset = torch.zeros_like(e.age)
        self.disturbance = torch.zeros_like(e.phase)
        self.left = torch.where(
            self.side == 1, 0.0, torch.where(self.side == 3, 0.25, 1.0)
        )
        self.right = torch.where(
            self.side == 2, 0.0, torch.where(self.side == 4, 0.25, 1.0)
        )
        self.reset(51)

    def reset(self, seed):
        stream = STREAMS[self.stream] + seed
        self.actor.load_state_dict(load_file(ACTORS[seed], device="cuda:0"))
        e = self.e
        e.course("level")
        e.restart(stream, False)
        # Give all conditions and arms the same starts, gait phase, onset
        # and ordinary kick within a pair. Onset in controls is a pseudo-time.
        for v in e.pool:
            v.copy_(v[:: self.groups].repeat_interleave(self.groups, dim=0))
        e.choose(torch.ones_like(e.failed))
        rng = np.random.default_rng([stream, 2731])
        step = rng.integers(ONSET[0], ONSET[1] + 1, self.starts)
        sign = rng.choice([-1.0, 1.0], self.starts)
        self.onset.copy_(
            torch.as_tensor(step, device=GPU).repeat_interleave(self.groups)
        )
        self.disturbance.copy_(
            torch.as_tensor(sign, device=GPU).repeat_interleave(self.groups)
            * EXTRA_SHOVE
            * (self.side == 5)
        )

    def advance(self, a):
        # The perturbation occurs *after* the policy selected this command.
        e = self.e
        enabled = e.age >= self.onset
        e.actuator[:, 2].copy_(torch.where(enabled, self.left, 1.0))
        e.actuator[:, 5].copy_(torch.where(enabled, self.right, 1.0))
        e.vel[:, 1].add_(self.disturbance * (e.age == self.onset))
        e.advance(a)


@torch.no_grad()
def traces(stream, starts, net=None, mean=None, scale=None):
    """Collect labeled one-step transitions on the development streams only."""
    if stream == "test":
        raise ValueError("Test episodes are never used in development")
    replay = Replay(stream, starts)
    e = replay.e

    def step():
        x = e.observation()
        action = replay.actor(x).tanh()
        replay.advance(action)
        inp = features(x, action, e.observation())
        if net is None:
            # Only use the first 16 transitions after a failure.
            idx = e.age - 1 - replay.onset
            label = torch.where(idx < 0, 0, replay.side)
            valid = (~e.failed) & ((idx < 16) | (replay.side == 0))
            return inp, torch.where(valid, label, -1)
        high, which = net((inp - mean) / scale).softmax(1).max(1)
        return torch.stack([high, which, ~e.failed], 1), replay.onset

    graph, data = capture(step)
    history = [torch.empty((LENGTH, *v.shape), device=GPU, dtype=v.dtype) for v in data]
    output = []
    for s in SEEDS:
        replay.reset(s)
        for t in range(LENGTH):
            graph.replay()
            for src, dst in zip(data, history, strict=True):
                dst[t].copy_(src)
        e.check()
        output.append([v.clone() for v in history])
    return tuple(torch.cat(p, 1) for p in zip(*output, strict=True))


def finish(info, start):
    info.update(
        total_s=now() - start, peak_torch_bytes=torch.cuda.max_memory_allocated()
    )
