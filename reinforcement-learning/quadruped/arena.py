"""Batched simulation. Dynamics, randomization and metrics live on CUDA."""

import math
import time

import mujoco as mj
import mujoco_warp as mw
import torch
import warp as wp
from robot import xml

GPU = "cuda"
N = 2048
LENGTH = 250
FAULT = 2
PAD = 0.031


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def axes(q):
    s, x, y, z = q[:, 3:7].unbind(1)
    up = torch.stack(
        [2 * (x * z - y * s), 2 * (y * z + x * s), 1 - 2 * (x * x + y * y)], 1
    )
    forward = torch.stack(
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * s), 2 * (x * z + y * s)], 1
    )
    return up, forward


def cold(n, g):
    draws = torch.rand(n, 38, generator=g, device=GPU) * 2 - 1
    pos = torch.zeros(n, 19, device=GPU)
    pos[:, 2] = 0.393 + 0.01 * draws[:, 0]
    pos[:, 3] = torch.cos(0.09 * draws[:, 1])
    pos[:, 6] = torch.sin(0.09 * draws[:, 1])
    pos[:, 7:] = torch.tensor([0, 0.55, -1.1] * 4, device=GPU) + draws[:, 2:14] * 0.065
    vel = draws[:, 14:32] * 0.24
    vel[:, :3] *= 0.55
    return pos, vel, draws


class Arena:
    def __init__(self, n=N, loads=(0,)):
        self.n = n
        self.models = {}
        self.inputs = {}
        self.graphs = {}
        self.g = torch.Generator(GPU)
        self.diagonal = torch.tensor([1.0, -1.0, -1.0, 1.0], device=GPU)
        self.rhythm = torch.tensor(1.0, device=GPU)
        self.nom = torch.tensor([0.0, 0.55, -1.10] * 4, device=GPU)
        self.scale = torch.tensor([0.35, 0.65, 0.72] * 4, device=GPU)
        self.actuator = torch.ones(n, 12, device=GPU)
        self.last = torch.zeros_like(self.actuator)
        self.i = torch.arange(n, device=GPU)
        self.phase = torch.zeros(n, device=GPU)
        self.age = torch.zeros(n, device=GPU, dtype=torch.int32)
        self.kick = torch.zeros(n, 2, device=GPU)
        self.failed = torch.zeros(n, dtype=torch.bool, device=GPU)
        self.outside = self.failed.clone()
        self.touch = torch.zeros(n, 4, dtype=torch.bool, device=GPU)
        self.air = self.touch.clone()
        self.count = self.touch.int()
        self.bad = torch.zeros(n, dtype=torch.int32, device=GPU)
        self.farthest = torch.zeros(n, device=GPU)
        self.bump = torch.zeros(n, device=GPU)
        for weight in loads:
            self.add(weight)
        self.course("level")

    def add(self, weight):
        host = mj.MjModel.from_xml_string(xml(weight))
        model = mw.put_model(host, batch_sizes={"geom_friction": self.n})
        model.opt.warn_overflow &= ~(
            mw.OverflowType.ITERATIONS | mw.OverflowType.LS_ITERATIONS
        )
        model.opt.gravity = wp.zeros(self.n, dtype=wp.vec3)
        wp.to_torch(model.opt.gravity)[:, 2] = -9.81
        self.models[weight] = (host, model)
        self.inputs[weight] = (
            wp.to_torch(model.geom_friction),
            wp.to_torch(model.opt.gravity),
        )
        if not hasattr(self, "d"):
            self.d = mw.make_data(host, nworld=self.n, nconmax=12, njmax=64)
            self.pos = wp.to_torch(self.d.qpos)
            self.vel = wp.to_torch(self.d.qvel)
            self.torque = wp.to_torch(self.d.ctrl)
            self.warm = wp.to_torch(self.d.qacc_warmstart)
            self.simtime = wp.to_torch(self.d.time)
            self.overflow = wp.to_torch(self.d.overflow)
            self.geom = wp.to_torch(self.d.geom_xpos)
            self.feet = [host.geom(k + "_pad").id for k in ("FL", "FR", "HL", "HR")]
            self.foot_ids = torch.tensor(self.feet, device=GPU)
        self.pos[:, 7:] = self.nom
        mw.step(model, self.d)
        torch.cuda.synchronize()
        with wp.ScopedCapture() as capture:
            mw.step(model, self.d)
        self.graphs[weight] = capture.graph

    def course(self, task, seed=19):
        self.task = task
        self.load = 3 if task == "load" else 0
        friction, gravity = self.inputs[self.load]
        self.graph = self.graphs[self.load]
        f = torch.full((self.n,), 0.9, device=GPU)
        incline = torch.zeros_like(f)
        self.actuator.fill_(1)
        if task == "slick":
            f.fill_(0.26)
        elif task == "hill":
            incline.fill_(9.0)
        elif task == "knee":
            self.actuator[:, FAULT] = 0
        elif task == "right":
            self.actuator[:, 5] = 0
        elif task == "hind":
            self.actuator[:, 11] = 0
        elif task == "mixed":
            gen = torch.Generator(GPU).manual_seed(seed)
            d = torch.rand(self.n, 3, device=GPU, generator=gen)
            f = 0.35 + d[:, 0] * 0.75
            incline = -5.0 + d[:, 1] * 12
            self.actuator[:] = 0.75 + d[:, 2:3] * 0.25
        elif task == "other_knees":
            group = self.i % 4
            self.actuator[group == 1, 5] = 0
            self.actuator[group == 2, 8] = 0
            self.actuator[group == 3, 11] = 0
        elif task not in ("load", "level"):
            raise KeyError(task)
        friction[:, :, 0].copy_(f[:, None])
        gravity[:, 0] = -9.81 * torch.sin(torch.deg2rad(incline))
        gravity[:, 1] = 0
        gravity[:, 2] = -9.81 * torch.cos(torch.deg2rad(incline))

    def restart(self, seed, training):
        self.training = training
        self.g.manual_seed(seed)
        self.pool = cold(self.n, self.g)
        self.choose(torch.ones_like(self.failed))
        self.overflow.zero_()
        self.bad.zero_()
        self.failed.zero_()
        self.outside.zero_()
        self.farthest.zero_()
        self.bump.zero_()
        self.air.zero_()
        self.touch.zero_()
        self.count.zero_()

    def choose(self, mask):
        pos, vel, d = self.pool

        def replace(arr, val=0.0):
            arr.copy_(torch.where(mask[:, None], val, arr))

        replace(self.pos, pos)
        replace(self.vel, vel)
        replace(self.warm)
        replace(self.last)
        self.phase.copy_(torch.where(mask, math.pi * d[:, 32], self.phase))
        self.simtime.masked_fill_(mask, 0.0)
        self.age.masked_fill_(mask, 0)
        replace(self.kick, d[:, 33:35] * 0.38)

    def observation(self):
        up, heading = axes(self.pos)
        return torch.cat(
            [
                self.vel[:, :3],
                self.vel[:, 3:6] * 0.25,
                up,
                heading,
                (self.pos[:, 2:3] - 0.35) * 5,
                self.pos[:, 7:] - self.nom,
                self.vel[:, 6:] * 0.06,
                self.last,
                torch.sin(self.phase[:, None]),
                torch.cos(self.phase[:, None]),
            ],
            1,
        ).clamp(-6.0, 6.0)

    def advance(self, a):
        action = a.clamp(-1.0, 1.0)
        target = self.nom + self.scale * action
        self.vel[:, :2].add_(self.kick * (self.age == 90)[:, None])
        energy = torch.zeros_like(self.phase)
        for _ in range(4):
            effort = (45.0 * (target - self.pos[:, 7:]) - 1.15 * self.vel[:, 6:]).clamp(
                -24.0, 24.0
            ) * self.actuator
            self.torque.copy_(effort)
            self.overflow.zero_()
            if torch.cuda.is_current_stream_capturing():
                mw.step(self.models[self.load][1], self.d)
            else:
                wp.capture_launch(self.graph)
            self.bad.bitwise_or_(self.overflow)
            energy.add_(effort.square().sum(1))
        self.age.add_(1)
        self.phase.add_(0.04 * math.pi * 2)
        up, heading = axes(self.pos)
        h = self.pos[:, 2]
        vx, vy, vz = self.vel[:, :3].unbind(1)
        down = (h < 0.19) | (up[:, 2] < 0.62)
        limit = self.age >= LENGTH
        reward = (
            1.8 * vx.clamp(-1.0, 1.0)
            + 1.2 * torch.exp(-4 * (vx - 0.85).square())
            + 0.2
            - 0.7 * vy.square()
            - 0.28 * vz.square()
            - 2.0 * (1 - up[:, 2])
            - 1.1 * (1 - heading[:, 0])
            - 0.035 * self.vel[:, 3:6].square().sum(1)
            - 9 * (h - 0.34).square()
            - 0.014 * (action - self.last).square().sum(1)
            - 0.00010 * energy
            - 0.025 * (self.pos[:, 7:] - self.nom).square().sum(1)
            - 4.0 * down.float()
        )
        if self.training:
            pads = self.geom.index_select(1, self.foot_ids)[:, :, 2]
            swing = self.phase.sin()[:, None] * self.diagonal > 0.25
            clear = ((pads - PAD - 0.004) / 0.055).clamp(0.0, 1.0)
            close = ((PAD + 0.02 - pads) / 0.018).clamp(0.0, 1.0)
            reward += self.rhythm * 1.6 * torch.where(swing, clear, close).mean(1)
        self.last.copy_(action)
        if self.training:
            self.choose(down | limit)
        else:
            self.failed.logical_or_(down)
            self.outside.logical_or_(self.pos[:, 1].abs() > 0.75)
            foot = self.geom.index_select(1, self.foot_ids)[:, :, 2]
            low = foot < PAD + 0.006
            high = foot > PAD + 0.025
            self.air.logical_or_(self.touch & high)
            self.count.add_((self.air & low).int())
            self.air.logical_and_(~low)
            self.touch.logical_or_(low)
            self.farthest.copy_(
                torch.where(~self.failed, self.pos[:, 0], self.farthest)
            )
            self.bump.copy_(torch.maximum(self.bump, self.pos[:, 1].abs()))
        return reward, down, limit

    def check(self):
        if (self.bad & ~(512 | 1024)).any().item():
            raise RuntimeError(f"constraint capacity exceeded {self.bad.max().item()}")
        if (
            not torch.isfinite(self.pos).all().item()
            or not torch.isfinite(self.vel).all().item()
        ):
            raise RuntimeError("non-finite state")

    def outcomes(self):
        legs = (self.count >= 2).int().sum(1)
        good = (~self.failed) & (~self.outside) & (self.farthest >= 2.5) & (legs >= 3)
        return torch.stack(
            [
                self.farthest,
                self.failed.float(),
                self.outside.float(),
                legs.float(),
                good.float(),
                self.bump,
            ],
            1,
        )
