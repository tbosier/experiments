"""Ten small finite-horizon problems. Only the evaluator gets the exact solution."""

import numpy as np
import torch

N = 10
H = 8
S = 16
NAMES = (
    "Stock A",
    "Stock B",
    "Corridor A",
    "Corridor B",
    "Dispatch A",
    "Dispatch B",
    "Stopping A",
    "Stopping B",
    "Gates A",
    "Gates B",
)


def transition(task, s, a, z):
    """Integer state, binary action and one of 16 equally likely shocks."""
    family, variant = divmod(task, 2)
    if family == 0:
        # Demand takes one of two values. Replenishment precedes demand.
        level = s + 5 * a - (1 + variant + 2 * (z % 2))
        return min(15, max(0, level)), -0.12 * abs(level - 6) - 0.3 * max(0, -level)
    if family == 1:
        goal = 6 + 2 * variant
        if s == goal:
            return goal, 1.0
        step = (2 * a - 1) * (z >= 3)
        new = min(15, max(0, s + step))
        return new, float(new == goal)
    if family == 2:
        stock, job = divmod(s, 4)
        accept = int(a and stock > 0)
        price = ((1, 3, 6, 10), (1, 2, 4, 10))[variant][job]
        return (stock - accept) * 4 + z % 4, accept * price / 10
    if family == 3:
        if s == 15:
            return 15, 0.0
        if a:
            return 15, s / 14
        return min(14, z), (-0.02 if variant == 0 else -0.09)
    # State encodes two possession bits and two requirement bits. Every step
    # presents a new pair. Opening a forbidden gate also costs a point.
    keys, needed = divmod(s, 4)
    ok = (keys & needed) == needed if variant == 0 else bool(keys & needed)
    return z, 1.0 if a == int(ok) else -1.0


def features(task, t, s):
    family, _variant = divmod(task, 2)
    return [
        s / 7.5 - 1,
        (s // 4) / 1.5 - 1,
        (s % 4) / 1.5 - 1,
        *[1 if s & (1 << j) else -1 for j in range(4)],
        2 * t / (H - 1) - 1,
        *[float(family == i) for i in range(5)],
        *[0.55 * float(task == i) for i in range(N)],
        *[0.5 * float(s == i) for i in range(S)],
    ]


def solve(nxt, reward, optimal):
    v = np.zeros(S)
    choices = []
    for _ in range(H):
        q = (reward + v[nxt]).mean(-1)
        choices.append(q.argmax(1))
        v = q.max(1) if optimal else q.mean(1)
    return v.mean(), np.array(choices[::-1])


class Suite:
    def __init__(self, device):
        self.device = device
        data = np.array(
            [
                [
                    [[transition(task, s, a, z) for z in range(S)] for a in range(2)]
                    for s in range(S)
                ]
                for task in range(N)
            ]
        )
        nxt = data[..., 0].astype(int)
        reward = data[..., 1]
        self.nxt = torch.tensor(nxt, device=device)
        self.reward = torch.tensor(reward, device=device, dtype=torch.float32)
        self.x = torch.tensor(
            [
                [[features(task, t, s) for s in range(S)] for t in range(H)]
                for task in range(N)
            ],
            dtype=torch.float32,
            device=device,
        )
        self.dim = self.x.size(-1)
        optimum = [solve(nxt[i], reward[i], True) for i in range(N)]
        self.best = torch.tensor([p[0] for p in optimum], device=device)
        self.oracle = torch.tensor(np.array([p[1] for p in optimum]), device=device)
        self.random = torch.tensor(
            [solve(nxt[i], reward[i], False)[0] for i in range(N)], device=device
        )

    @torch.no_grad()
    def grade(self, ids, actions):
        # Evaluate every starting state and shock exactly by backward induction.
        n = len(ids)
        state = torch.arange(S, device=self.device)
        cols = (ids[:, None, None] * S + state) * 2 + actions.long()
        nxt = self.nxt.view(-1, S)[cols]
        rew = self.reward.view(-1, S)[cols]
        v = torch.zeros(n, S, device=self.device)
        row = torch.arange(n, device=self.device)[:, None, None]
        for t in reversed(range(H)):
            v = (rew[:, t] + v[row, nxt[:, t]]).mean(-1)
        return (
            (v.mean(1) - self.random[ids]) / (self.best[ids] - self.random[ids])
        ).float()
