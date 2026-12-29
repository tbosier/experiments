"""Independent PPO policies batched on one device, plus offline skill rehearsal."""

import math

import torch
from torch import nn

from child_world import DIM, TOWNS, N, simulate

WIDTH = 64
LANES = 96
EPOCHS = 3
LR = 0.004
ENTROPY = 0.15
CLIP = 0.2
BOUND = 4.0
CAP = 32
CHECK = 1
PRACTICE = 128
NIGHT = 16
TARGET = 0.80
TEST = 512
VALID = 256


def initial(seeds, device, width=WIDTH):
    gens = [torch.Generator().manual_seed(s) for s in seeds]
    result = {}
    for i, (d, h) in enumerate(((DIM, width), (width, width), (width, 4))):
        scale = (0.12 if i == 2 else 1.35) / math.sqrt(d)
        result[f"w{i}"] = (
            torch.stack([torch.randn(d, h, generator=g) for g in gens]) * scale
        ).to(device)
        result[f"b{i}"] = torch.zeros(len(gens), 1, h, device=device)
    return result


def select(state, idx):
    return {k: v[idx] for k, v in state.items()}


def logits(w, world):
    x = world.x[None].expand(len(w["w0"]), -1, -1)
    for j in range(3):
        x = torch.baddbmm(w[f"b{j}"], x, w[f"w{j}"])
        if j < 2:
            x = x.relu()
    return BOUND * (x / BOUND).tanh() + world.mask


@torch.no_grad()
def evaluate(weights, world, trip):
    return simulate(world, trip, logits(weights, world).argmax(-1))


def snapshot(weights):
    return {k: v.detach().clone() for k, v in weights.items()}


def bytes_per_agent(w):
    return sum(v[0].nbytes for v in w.values())


class Fit:
    def __init__(self, w, lr=LR):
        self.w = {k: nn.Parameter(v.clone()) for k, v in w.items()}
        self.opt = torch.optim.Adam(
            self.w.values(), lr=lr, eps=1e-5, fused=next(iter(self.w.values())).is_cuda
        )

    def optimize(self, loss):
        self.opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        # Clip per actor. A global norm would couple otherwise independent agents.
        grads = [v.grad for v in self.w.values()]
        norm = sum(g.square().flatten(1).sum(1) for g in grads).sqrt()
        scale = (0.75 / norm.clamp_min(1e-7)).clamp_max(1)
        for g in grads:
            g.mul_(scale[:, None, None])
        self.opt.step()


def advantages(r, valid):
    """Undiscounted rewards to go. Subtract the other lanes' mean at each station."""
    ret = r.flip(1).cumsum(1).flip(1)
    count = valid.sum(2, keepdim=True)
    others = ((ret * valid).sum(2, keepdim=True) - ret) / (count - 1).clamp_min(1)
    adv = (ret - others) * valid
    rms = (adv.square().sum((1, 2)) / valid.sum((1, 2))).sqrt()
    return adv / rms[:, None, None].clamp_min(0.001)


class Learner(Fit):
    def __init__(self, w, world):
        super().__init__(w)
        self.world = world
        self.count = torch.zeros(
            len(next(iter(self.w.values()))), len(world.x), device=world.device
        )

    def policy_logits(self):
        return logits(self.w, self.world)

    def update(self, trip, coins):
        with torch.no_grad():
            logp = self.policy_logits().log_softmax(2)
            cdf = logp.exp().cumsum(-1)[:, :, :3]
            cdf[:, :, 1:].masked_fill_((self.world.mask[:, 2] < 0)[None, :, None], 1.0)
            idx, act, rew, valid = simulate(self.world, trip, cdf, coins, record=True)
        self.optimize_rollout(logp, idx, act, rew, valid)

    def optimize_rollout(self, logp, idx, act, rew, valid):
        with torch.no_grad():
            adv = advantages(rew, valid).flatten(1)
            used = valid.flatten(1).float()
            self.count.scatter_add_(1, idx.flatten(1), used)
            ids = (4 * idx + act).flatten(1)
            old = logp.flatten(1).gather(1, ids)
            n = used.sum(1)
        for _ in range(EPOCHS):
            lp = self.policy_logits().log_softmax(2)
            ratio = (lp.flatten(1).gather(1, ids) - old).exp()
            gain = torch.minimum(ratio * adv, ratio.clamp(1 - CLIP, 1 + CLIP) * adv)
            h = -(lp.exp() * lp).sum(2).gather(1, idx.flatten(1))
            self.optimize(-((gain + ENTROPY * h) * used).sum(1) / n)


def lesson_tasks(n, device, walk=False):
    # 32 of each lesson = 288 actions, equal to 96 three-move walks.
    ids = [N] * LANES if walk else list(range(N, N + 6)) * (LANES // 3)
    return torch.tensor(ids, device=device).expand(n, -1)


def childhood(world, base, rules, walk=False, steps=PRACTICE, seed=580314):
    rng = world.generator(seed)
    tasks = lesson_tasks(len(rules), world.device, walk)
    agent = Learner(base, world)
    for _ in range(steps):
        trip = world.draw(tasks, rules, tasks.size(1), rng)
        coins = torch.rand(10, *tasks.shape, generator=rng, device=world.device)
        agent.update(trip, coins)
    return snapshot(agent.w), agent.count


@torch.no_grad()
def traces(world, w, count):
    # Only action distributions at visited observations survive.
    normalized = count / count.sum(1, keepdim=True).clamp_min(1)
    return logits(w, world).softmax(2) * normalized[:, :, None]


class Sleep(Fit):
    def __init__(self, w, world, targets):
        super().__init__(w, lr=0.002)
        self.world = world
        self.targets = targets / targets.sum((1, 2), keepdim=True).clamp_min(1e-6)

    def practice(self, n):
        for _ in range(n):
            lp = logits(self.w, self.world).log_softmax(2)
            self.optimize(-(lp * self.targets).sum((1, 2)))
        return snapshot(self.w)


def nearest(order, pos):
    """Most shared mechanics, then most recent. No outcome or secret rule access."""
    if pos == 0:
        raise ValueError("No prior town")
    weights = torch.tensor(
        [[len(set(a) & set(b)) for a in TOWNS] for b in TOWNS], device=order.device
    )
    similarities = weights[order[:, :pos], order[:, pos, None]]
    return pos - 1 - similarities.flip(1).argmax(1)


def retrieve(memory, idx):
    rows = torch.arange(len(idx), device=idx.device)
    return {k: torch.stack([z[k] for z in memory], dim=1)[rows, idx] for k in memory[0]}
