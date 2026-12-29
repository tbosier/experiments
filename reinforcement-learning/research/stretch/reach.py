"""Closed-loop lift and extension control in Hello Robot's Stretch table scene."""

from contextlib import chdir
from pathlib import Path
from time import perf_counter

import mujoco as mj
import mujoco_warp as mw
import torch
import warp as wp
from torch import nn

DEVICE = "cuda:0"
WORLDS = 128
TICKS = 50
HORIZON = 14
HOLD = 3
TOLERANCE = 0.02
STD = 0.32


def now():
    torch.cuda.synchronize()
    return perf_counter()


@wp.kernel
def track_flags(current: wp.array(dtype=wp.int32), seen: wp.array(dtype=wp.int32)):
    i = wp.tid()
    seen[i] = seen[i] | current[i]


class Stretch:
    """Ten commanded decisions per second on the GPU. The base remains free."""

    def __init__(self, models):
        with chdir(models):
            xml = Path("scene.xml").read_text()
            if 'file="stretch.xml"' not in xml:
                raise ValueError("Unexpected scene, check the source revision")
            m = mj.MjModel.from_xml_string(
                xml.replace('file="stretch.xml"', 'file="stretch_mj_3.3.0.xml"')
            )
        self.dt = m.opt.timestep
        assert self.dt == 0.002
        d = mj.MjData(m)
        mj.mj_resetDataKeyframe(m, d, m.key("home").id)
        self.lift = m.joint("joint_lift").qposadr[0]
        first = m.joint("joint_arm_l3").qposadr[0]
        self.arm = slice(first, first + 4)
        assert m.joint("joint_arm_l0").qposadr[0] == first + 3
        self.up = m.actuator("lift").id
        self.out = m.actuator("arm").id
        self.left = m.body("rubber_tip_left").id
        self.right = m.body("rubber_tip_right").id
        # The home key supplies controls only. Start above the table, at rest.
        d.qpos[self.lift] = d.ctrl[self.up] = 0.68
        d.qpos[self.arm] = 0.06
        d.ctrl[self.out] = 0.24
        mj.mj_forward(m, d)
        self.origin = torch.tensor(
            (d.xpos[self.left] + d.xpos[self.right]) / 2,
            device=DEVICE,
            dtype=torch.float32,
        )
        self.model = mw.put_model(m)
        self.data = mw.put_data(m, d, nworld=WORLDS, nconmax=128, njmax=512)
        self.q = wp.to_torch(self.data.qpos)
        self.v = wp.to_torch(self.data.qvel)
        self.warm = wp.to_torch(self.data.qacc_warmstart)
        self.ctrl = wp.to_torch(self.data.ctrl)
        self.clock = wp.to_torch(self.data.time)
        self.bodies = wp.to_torch(self.data.xpos)
        self.home = self.q.clone()
        self.flags = wp.zeros(WORLDS, dtype=wp.int32)
        self.initial_ctrl = self.ctrl.clone()
        self.tick()
        wp.synchronize()
        with wp.ScopedCapture() as capture:
            self.tick()
        self.graph = capture.graph

    def tick(self):
        mw.step(self.model, self.data)
        wp.launch(track_flags, dim=WORLDS, inputs=[self.data.overflow, self.flags])

    def reset(self, generator, far, reduced):
        self.q.copy_(self.home)
        self.v.zero_()
        self.warm.zero_()
        self.ctrl.copy_(self.initial_ctrl)
        self.clock.zero_()
        self.flags.zero_()
        self.gain = (0.096, 0.063) if reduced else (0.12, 0.09)
        sample = 2 * torch.rand(WORLDS, 2, device=DEVICE, generator=generator) - 1
        offset = (0.105 + 0.06 * sample.abs()).copysign(sample) if far else sample * 0.1
        self.goal = self.origin.repeat(WORLDS, 1)
        self.goal[:, 1:] += offset
        return self.goal - self.origin

    def advance(self, action):
        self.ctrl[:, self.up] = (
            self.q[:, self.lift] + self.gain[0] * action[:, 0]
        ).clamp(0, 1.1)
        self.ctrl[:, self.out] = (
            self.q[:, self.arm].sum(1) + self.gain[1] * action[:, 1]
        ).clamp(0, 0.52)
        for _ in range(TICKS):
            wp.capture_launch(self.graph)
        # xpos corresponds to the start of the last 2 ms tick in a MuJoCo step.
        tips = (self.bodies[:, self.left] + self.bodies[:, self.right]) * 0.5
        return self.goal - tips

    def check(self):
        if self.flags.numpy().any():
            raise RuntimeError("MuJoCo Warp reported an overflow")
        if not (self.q.isfinite().all() & self.v.isfinite().all()):
            raise RuntimeError("Nonfinite robot state")
        if (self.clock - self.dt * TICKS * HORIZON).abs().max() > 0.0001:
            raise RuntimeError("Simulation clocks disagree")


def actor():
    # An odd policy makes the same correction with opposite sign on reversal.
    net = nn.Sequential(
        nn.Linear(2, 16, bias=False, device=DEVICE),
        nn.Tanh(),
        nn.Linear(16, 2, bias=False, device=DEVICE),
    )
    nn.init.normal_(net[-1].weight, std=0.02)
    return net


def proportional(obs):
    # Observation is signed (world y, world z) error in decimetres.
    y, z = obs.unbind(1)
    return torch.stack([2 * z, -1.5 * y], dim=1)


class PPO:
    """Fixed-horizon PPO. Only actor weights can cross the lesson boundary."""

    def __init__(self, seed, prior=None):
        torch.manual_seed(seed)
        self.generator = torch.Generator(DEVICE).manual_seed(seed + 10000)
        self.actor = actor()
        if prior is not None:
            self.actor.load_state_dict(prior)
        self.critic = nn.Sequential(
            nn.Linear(3, 32, device=DEVICE),
            nn.Tanh(),
            nn.Linear(32, 1, device=DEVICE),
        )
        self.opt = torch.optim.Adam(
            [
                {"params": self.actor.parameters(), "lr": 0.004},
                {"params": self.critic.parameters(), "lr": 0.008},
            ],
            fused=True,
        )

    @torch.no_grad()
    def collect(self, env, target):
        err = env.reset(self.generator, far=target, reduced=target)
        frames = []
        for t in range(HORIZON):
            obs = err[:, 1:] * 10
            remain = torch.full_like(obs[:, :1], 1 - t / HORIZON)
            mean = self.actor(obs)
            raw = mean + STD * torch.randn(
                mean.shape, device=DEVICE, generator=self.generator
            )
            command = raw.tanh()
            err = env.advance(command)
            dist = err.norm(dim=1)
            reward = -dist * 10 + 0.25 * torch.exp(-dist / 0.035)
            frames.append(torch.cat([obs, remain, raw, mean, reward[:, None]], dim=1))
        env.check()
        samples = torch.stack(frames)
        value = self.critic(samples[:, :, :3]).squeeze(-1)
        reward = samples[:, :, -1]
        advantage = torch.empty_like(value)
        future = carry = 0.0
        for t in reversed(range(HORIZON)):
            delta = reward[t] + 0.97 * future - value[t]
            carry = delta + (0.97 * 0.9) * carry
            advantage[t] = carry
            future = value[t]
        returns = advantage + value
        standardized = (advantage - advantage.mean()) / (advantage.std() + 1e-6)
        batch = torch.cat(
            [samples[:, :, :-1], standardized[:, :, None], returns[:, :, None]], dim=2
        ).flatten(0, 1)
        return batch, reward.mean()

    def update(self, env, target):
        batch, reward = self.collect(env, target)
        for _ in range(4):
            order = torch.randperm(len(batch), generator=self.generator, device=DEVICE)
            for ids in order.chunk(4):
                obs, raw, old, adv, returns = batch[ids].split([3, 2, 2, 1, 1], dim=1)
                mean = self.actor(obs[:, :2])
                delta = ((raw - old).square() - (raw - mean).square()).sum(
                    1, keepdim=True
                )
                ratio = (delta / (2 * STD**2)).clamp(-12, 12).exp()
                policy = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                value = (self.critic(obs) - returns).square().mean()
                self.opt.zero_grad(set_to_none=True)
                (policy + 0.5 * value).backward()
                self.opt.step()
        return reward.item()


@torch.no_grad()
def evaluate(env, policy, seed, far=True, reduced=True, frozen_error=False):
    generator = torch.Generator(DEVICE).manual_seed(seed)
    err = env.reset(generator, far, reduced)
    first = err
    errors = [err]
    commands = []
    for _ in range(HORIZON):
        obs = first if frozen_error else err
        command = policy(obs[:, 1:] * 10).tanh()
        err = env.advance(command)
        errors.append(err)
        commands.append(command)
    env.check()
    errors = torch.stack(errors, dim=1)
    distances = errors.norm(dim=2)
    success = (distances[:, -HOLD:] <= TOLERANCE).all(1)
    return {
        "successes": success.sum().item(),
        "mean_final_mm": 1000 * distances[:, -1].mean().item(),
        "mean_start_mm": 1000 * distances[:, 0].mean().item(),
    }, {
        "errors": errors.cpu().numpy(),
        "commands": torch.stack(commands, dim=1).cpu().numpy(),
        "passed": success.cpu().numpy(),
    }
