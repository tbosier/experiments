"""One independent Q network per seed and condition, batched on one device."""

import itertools
import math
import time

import numpy as np
import torch
from torch import nn

from tasks import CELLS, DIM, FORMULAS, GLYPHS, MARKED, OPEN, TRUTH, codebook

WIDTH = 64
LAYERS = (DIM, WIDTH, WIDTH, 1)
ARMS = ("scratch", "symbols", "logic")
VIEWS = ("plain", "gates")
CASES = tuple(f"{view}_{arm}" for view in VIEWS for arm in ARMS) + ("gates_reader",)


def tensor(data, device):
    return torch.as_tensor(data, device=device)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def initial(seeds, device):
    """Initialize on CPU so a single model can be reconstructed independently."""
    params = {}
    generators = [torch.Generator().manual_seed(s) for s in seeds]
    for i, (n, m) in enumerate(itertools.pairwise(LAYERS)):
        gain = math.sqrt(2) if m > 1 else 0.5
        w = torch.stack([torch.randn(n, m, generator=g) for g in generators])
        params[f"w{i}"] = (w * (gain / math.sqrt(n))).to(device)
        params[f"b{i}"] = torch.zeros(len(seeds), 1, m, device=device)
    return params


def concatenate(*states):
    return {k: torch.cat([s[k] for s in states]) for k in states[0]}


def evaluate(params, x):
    for i in range(len(LAYERS) - 1):
        x = torch.baddbmm(params[f"b{i}"], x, params[f"w{i}"])
        if i < len(LAYERS) - 2:
            x = x.relu()
    return x.squeeze(-1)


class Learner:
    def __init__(self, state, lr):
        self.params = {k: nn.Parameter(t.clone()) for k, t in state.items()}
        self.opt = torch.optim.Adam(
            self.params.values(), lr=lr, fused=state["w0"].is_cuda
        )

    def snapshot(self):
        return {k: t.detach().clone() for k, t in self.params.items()}

    def update(self, q, y):
        # Average over samples, sum over independent replicas. No shared gradient.
        loss = (q - y).square().mean(dim=1).sum()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()


class Bandit:
    """Four options, one true statement and one independently marked glyph."""

    def __init__(self, count, device, seed, allowed=None):
        self.count = count
        self.device = device
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.formulas = tensor(FORMULAS, device)
        self.glyphs = tensor(GLYPHS, device)
        self.truth = tensor(codebook(TRUTH, allowed), device)
        self.marked = tensor(codebook(MARKED), device)
        self.columns = torch.arange(4, device=device)

    def randint(self, high, *shape):
        return torch.randint(high, shape, generator=self.rng, device=self.device)

    def draw(self, batch):
        n = self.count
        x = torch.zeros((n, batch, 4, DIM), device=self.device)
        labels = []
        for table, features, offset in (
            (self.marked, self.glyphs, 8),
            (self.truth, self.formulas, 0),
        ):
            target = self.randint(4, n, batch)
            correct = (target[..., None] == self.columns).long()
            ids = table[correct, self.randint(table.shape[1], n, batch, 4)]
            x[..., offset : offset + 8] = features[ids]
            labels.append(target)
        return x.view(n, -1, DIM), torch.cat(labels)


def pretrain(base, cfg, device, allowed=None):
    n = len(base["w0"])
    bandit = Bandit(n, device, cfg.rng + 53, allowed)
    net = Learner(concatenate(base, base), cfg.pre_lr)
    batch = cfg.batch
    start = sync(device)
    for _ in range(cfg.pre_steps):
        menus, answer = bandit.draw(batch)
        q = evaluate(net.params, menus.repeat(2, 1, 1)).view(2 * n, batch, 4)
        # 50% exploration. The learner gets only the chosen option's reward.
        with torch.no_grad():
            r = bandit.randint(8, n, batch).repeat(2, 1)
            action = torch.where(r < 4, r, q.argmax(2))
            reward = (action == answer).float()
        net.update(q.gather(2, action[..., None]).squeeze(2), reward)
    elapsed = sync(device) - start
    return concatenate(base, net.snapshot()), elapsed


@torch.no_grad()
def quiz(states, cfg, device, batches=8, allowed=None):
    """All policies answer identical new menus, with both targets scored."""
    n = cfg.seeds
    copies = len(states["w0"]) // n
    bandit = Bandit(n, device, cfg.rng + 97, allowed)
    scores = []
    for _ in range(batches):
        menus, targets = bandit.draw(128)
        q = evaluate(states, menus.repeat(copies, 1, 1)).view(copies, n, 128, 4)
        score = (q.argmax(3)[:, None] == targets.view(2, n, 128)[None]).float().mean(3)
        scores.append(score)
    return torch.stack(scores).mean(0).cpu().numpy()


@torch.no_grad()
def extract_reader(logic, device):
    """Tabulate the frozen Q network, marginalizing out the irrelevant glyph.

    Threshold expected reward at 1/2. No truth labels are consulted here.
    """
    inputs = torch.zeros((64, 64, DIM), device=device)
    inputs[:, :, :8] = tensor(FORMULAS, device)[:, None]
    inputs[:, :, 8:16] = tensor(GLYPHS, device)
    x = inputs.reshape(1, -1, DIM).expand(len(logic["w0"]), -1, -1)
    q = evaluate(logic, x).reshape(-1, 64, 64)
    return (q.mean(2) > 0.5).cpu().numpy()


class World:
    def __init__(self, mazes, device, reader=None):
        self.n = len(mazes)
        self.device = device
        self.goals = tensor([m.goal for m in mazes], device)[:, None]
        self.edges = tensor(np.stack([m.edges for m in mazes]), device)
        plain = np.stack([m.features("plain") for m in mazes])
        if reader is None:
            self.features = tensor(plain[None], device)
            return
        gated = np.stack([m.features("gates") for m in mazes])
        decoded = plain.copy()
        for i, m in enumerate(mazes):
            decoded[i, :, :, OPEN] = np.where(reader[i, m.codes], 1, -1)
        features = [plain] * len(ARMS) + [gated] * len(ARMS) + [decoded]
        self.features = tensor(np.stack(features), device)

    def groups(self, copies):
        # Layout in memory is [source, case, seed].
        x = self.features.view(-1, CELLS * 4, DIM).repeat(copies, 1, 1)
        repeats = len(x) // self.n
        return (
            x,
            self.edges.view(self.n, -1).repeat(repeats, 1),
            self.goals.repeat(repeats, 1),
        )


@torch.no_grad()
def greedy_score(q, edges, goals, starts=None):
    """Exactly score every non-goal start. A deterministic policy loops or wins."""
    states = edges.shape[1] // 4
    action = q.view(-1, states, 4).argmax(2)
    successor = edges.view(-1, states, 4).gather(2, action[..., None]).squeeze(2)
    successor.scatter_(1, goals, goals)
    # Repeated squaring covers at least the longest possible simple path.
    for _ in range((states - 1).bit_length()):
        successor = successor.gather(1, successor)
    if starts is not None:
        return (successor.gather(1, starts) == goals).float().mean(1)
    return ((successor == goals).sum(1) - 1) / (states - 1)


@torch.no_grad()
def test_policy(states, world, copies=1):
    x, edges, goals = world.groups(copies)
    return greedy_score(evaluate(states, x), edges, goals).cpu().numpy()


def train_maze(states, world, cfg, stage, copies, on_check=None):
    """Online DQN. Replay stores indices into a deterministic, fixed maze."""
    device, n, batch = world.device, world.n, cfg.batch
    x, edges, goals = world.groups(copies)
    groups = len(x)
    state_count = edges.shape[1] // 4
    assert len(states["w0"]) == groups
    repeats = groups // n
    train_starts = getattr(world, "train_starts", None)
    eval_starts = getattr(world, "eval_starts", None)
    if train_starts is not None:
        train_starts = train_starts.repeat(repeats, 1)
    if eval_starts is not None:
        eval_starts = eval_starts.repeat(repeats, 1)
    pickup = getattr(world, "pickup", None)
    if pickup is not None:
        pickup = pickup.repeat(repeats, 1)
    rng = torch.Generator(device=device).manual_seed(cfg.rng + 1000 * stage)

    def paired(high, size):
        return torch.randint(high, (n, size), device=device, generator=rng).repeat(
            repeats, 1
        )

    def starts():
        if train_starts is not None:
            return train_starts.gather(1, paired(train_starts.size(1), batch))
        raw = paired(state_count - 1, batch)
        return raw + (raw >= goals).long()

    pos = starts()
    age = torch.zeros_like(pos)
    net = Learner(states, cfg.lr)
    target = net.snapshot()
    replay = torch.empty(
        (groups, cfg.buffer_steps * batch), dtype=torch.long, device=device
    )
    curve = []
    timings = []
    t0 = sync(device)
    for step in range(cfg.steps + 1):
        # Computing the whole small table is cheap. Only sampled transitions
        # contribute to the loss, and Q never sees the map or distances.
        q = evaluate(net.params, x)
        if step % cfg.interval == 0:
            curve.append(greedy_score(q, edges, goals, eval_starts))
            if on_check is not None:
                on_check(step, curve[-1], net, step == cfg.steps)
            timings.append(sync(device) - t0)
        if step == cfg.steps:
            break
        with torch.no_grad():
            epsilon = max(0.10, 1 - 0.9 * step / cfg.decay_steps)
            scores = q.view(groups, state_count, 4).gather(
                1, pos[..., None].expand(-1, -1, 4)
            )
            explore = paired(10000, batch) < round(10000 * epsilon)
            act = torch.where(explore, paired(4, batch), scores.argmax(2))
            index = 4 * pos + act
            off = step % cfg.buffer_steps * batch
            replay[:, off : off + batch] = index
            pos = edges.gather(1, index)
            age += 1
            reset = (pos == goals) | (age >= state_count)
            pos = torch.where(reset, starts(), pos)
            age.masked_fill_(reset, 0)
            sample = replay.gather(
                1, paired(min(step + 1, cfg.buffer_steps) * batch, cfg.replay)
            )
            nxt = edges.gather(1, sample)
            wall = nxt == (sample // 4)
            reward = torch.where(wall, -0.2, -0.01)
            if pickup is not None:
                reward = reward + 0.25 * pickup.gather(1, sample)
            if step % cfg.target_period == 0:
                # Reuse the fixed target network's state values until refresh.
                v = evaluate(target, x).view(groups, state_count, 4).amax(2)
            y = torch.where(nxt == goals, 1.0, reward + cfg.gamma * v.gather(1, nxt))
        net.update(q.gather(1, sample), y)
        if (step + 1) % cfg.target_period == 0:
            target = net.snapshot()
    return net.snapshot(), torch.stack(curve, dim=1).cpu().numpy(), np.array(timings)
