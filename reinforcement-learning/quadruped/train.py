"""CUDA-only PPO and deterministic walking evaluations."""

import torch
from arena import GPU, LENGTH, Arena, N, cold
from torch import nn

H = 32
B = H * N
OBS = 51


def model(out):
    net = nn.Sequential(
        nn.Linear(OBS, 128),
        nn.ELU(),
        nn.Linear(128, 128),
        nn.ELU(),
        nn.Linear(128, out),
    ).to(GPU)
    for i, l in enumerate(net):
        if isinstance(l, nn.Linear):
            nn.init.orthogonal_(
                l.weight, gain=1.25 if i < 4 else (1.0 if out == 1 else 0.03)
            )
            nn.init.zeros_(l.bias)
    return net


def capture(fn):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    import warp as wp

    with (
        torch.cuda.graph(graph, stream=torch.cuda.current_stream()),
        wp.ScopedCapture(external=True),
    ):
        result = fn()
    return graph, result


class Agent:
    def __init__(self):
        self.arena = Arena()
        self.arena.restart(5, True)
        self.actor = model(12)
        self.critic = model(1)
        self.params = [*self.actor.parameters(), *self.critic.parameters()]
        self.lr = torch.tensor(0.001, device=GPU)
        self.std = torch.tensor(0.34, device=GPU)
        self.opt = torch.optim.Adam(
            self.params, lr=self.lr, fused=True, capturable=True, eps=1.0e-5
        )
        self.idx = torch.arange(B, device=GPU)
        self.data = torch.zeros(B, OBS + 24 + 3, device=GPU)
        self.noise = torch.zeros(N, 12, device=GPU)
        self.gen = torch.Generator(GPU)
        self.forward, self.frame = capture(self.step)
        self.learn, self.loss = capture(self.epoch)
        self.buffers = [
            torch.empty((H, *v.shape), device=GPU, dtype=v.dtype) for v in self.frame
        ]

    def start(self, seed, task, initial=None):
        torch.manual_seed(234510 + seed)
        actor, critic = model(12), model(1)
        self.actor.load_state_dict(actor.state_dict() if initial is None else initial)
        self.critic.load_state_dict(critic.state_dict())
        for state in self.opt.state.values():
            for value in state.values():
                value.zero_()
        self.gen.manual_seed(786310 + seed)
        self.arena.course(task, 1450 + seed)
        # Captured kernels point to stable storage for the next set of resets.
        saved = self.arena.pool
        self.arena.restart(32510 + seed, True)
        for dst, src in zip(saved, self.arena.pool, strict=True):
            dst.copy_(src)
        self.arena.pool = saved

    @torch.no_grad()
    def step(self):
        s = self.arena.observation()
        mu = self.actor(s)
        val = self.critic(s).flatten()
        command = mu + self.noise * self.std
        reward, fall, timeout = self.arena.advance(command.tanh())
        return s, command, mu, val, reward * 0.1, fall, timeout

    def epoch(self):
        for idx in self.idx.split(B // 8):
            s, a, mu, _old, adv, ret = self.data[idx].split([OBS, 12, 12, 1, 1, 1], 1)
            pred = self.actor(s)
            ratio = (
                (
                    0.5
                    * ((a - mu).square() - (a - pred).square()).sum(1, keepdim=True)
                    / self.std.square()
                )
                .clamp(-12, 12)
                .exp()
            )
            pi = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
            value = self.critic(s)
            vf = (value - ret).square().mean()
            kl = 0.5 * (pred - mu).square().sum(1).mean() / self.std.square()
            loss = pi + 0.5 * vf + 0.0005 * pred.square().mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.params, 1.0)
            self.opt.step()
        return torch.stack([vf.detach(), kl.detach()])

    @torch.no_grad()
    def update(self, progress):
        self.std.fill_(0.35 - 0.17 * progress)
        for dst, src in zip(self.arena.pool, cold(N, self.arena.g), strict=True):
            dst.copy_(src)
        for i in range(H):
            self.noise.normal_(generator=self.gen)
            self.forward.replay()
            for dst, src in zip(self.buffers, self.frame, strict=True):
                dst[i].copy_(src)
        s, act, mu, v, r, fall, timeout = self.buffers
        last = self.critic(self.arena.observation()).flatten()
        future = torch.cat([v[1:], last[None]])
        delta = r + 0.99 * torch.where(timeout, v, future) * (~fall) - v
        carry = torch.zeros_like(last)
        adv = torch.empty_like(v)
        live = ~(fall | timeout)
        for i in reversed(range(H)):
            carry = delta[i] + 0.99 * 0.95 * live[i] * carry
            adv[i] = carry
        norm = (adv - adv.mean()) / (adv.std() + 1e-6)
        self.data.copy_(
            torch.cat(
                [
                    s,
                    act,
                    mu,
                    v.unsqueeze(-1),
                    norm.unsqueeze(-1),
                    (v + adv).unsqueeze(-1),
                ],
                2,
            ).flatten(0, 1)
        )
        self.lr.fill_(0.00085 * (1 - 0.75 * progress))
        for _ in range(4):
            self.idx.copy_(torch.randperm(B, device=GPU, generator=self.gen))
            self.learn.replay()
        return torch.stack(
            [
                r.mean(),
                fall.float().mean(),
                s[:, :, 0].mean(),
                self.loss[0],
                self.loss[1],
            ]
        )


@torch.no_grad()
def evaluate(eval_env, actor, task, seed=992055, trace=0):
    eval_env.course(task)
    eval_env.restart(seed, False)
    keep = []
    for _ in range(LENGTH):
        if trace:
            keep.append(eval_env.pos[:trace].clone())
        action = actor(eval_env.observation()).tanh()
        eval_env.advance(action)
    eval_env.check()
    if trace:
        keep.append(eval_env.pos[:trace].clone())
    return eval_env.outcomes(), torch.stack(keep) if trace else None
