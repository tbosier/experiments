"""Paired, counterbalanced ten-task PPO sequences with three forms of memory."""

import argparse
import copy
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from lifetime_world import NAMES, H, N, S, Suite

METHODS = ("scratch", "latest", "library", "rank4", "sleep", "probe")
RESTART_METHODS = ("scratch", "library", "rank4", "restart", "rank4_restart")
RESTART_SEEDS = tuple(range(321, 333))
PATIENCE = 4
LANES = 64
STEPS = LANES * H
EPOCHS = 4
CAP = 48
REPLAY = 64
TARGET = 0.90
SEEDS = tuple(range(113, 125))
TRIALS = 8
WIDTH = 32
RANK = 4


def make_net(dim, head=0.01):
    net = nn.Sequential(
        nn.Linear(dim, WIDTH),
        nn.Tanh(),
        nn.Linear(WIDTH, WIDTH),
        nn.Tanh(),
        nn.Linear(WIDTH, 1),
    )
    for i in (0, 2, 4):
        nn.init.orthogonal_(net[i].weight, head if i == 4 else 2**0.5)
        nn.init.zeros_(net[i].bias)
    return net


def sequences(seed):
    # Each task appears once at each position. Each block randomizes its neighbors.
    order = np.random.default_rng(72000 + seed).permutation(N)
    return np.stack([np.roll(order, i) for i in range(N)])


@torch.no_grad()
def act_score(suite, actor, ids):
    idx = torch.as_tensor(ids, dtype=torch.long)
    return suite.grade(idx, actor(suite.x[idx]).squeeze(-1) > 0).numpy()


def streams(seed, task):
    rng = torch.Generator().manual_seed(830000 + 100 * seed + int(task))
    return (
        torch.randint(S, (CAP, LANES), generator=rng),
        torch.randint(S, (CAP, H, LANES), generator=rng),
        torch.rand(CAP, H, LANES, generator=rng),
    )


@torch.no_grad()
def rollout(world, task, actor, critic, draws, k):
    # Computing logits on the finite observation grid avoids repeated network calls.
    # The optimizer sees only the visited states and their sampled rewards.
    obs = world.x[task]
    logits = actor(obs).squeeze(-1)
    chance = logits.sigmoid()
    values = critic(obs).squeeze(-1)
    state, shock, coins = (z[k] for z in draws)
    idx = torch.empty((H, LANES), dtype=torch.long)
    choice = torch.empty_like(idx)
    reward = torch.empty(H, LANES)
    nxt = world.nxt[task]
    rew = world.reward[task]
    for t in range(H):
        action = (coins[t] < chance[t, state]).long()
        idx[t] = state
        choice[t] = action
        reward[t] = rew[state, action, shock[t]]
        state = nxt[state, action, shock[t]]
    t = torch.arange(H)[:, None]
    value = values[t, idx]
    adv = torch.empty_like(value)
    carry = 0.0
    last = 0.0
    for j in reversed(range(H)):
        carry = reward[j] + last - value[j] + 0.95 * carry
        adv[j] = carry
        last = value[j]
    signs = choice.float() * 2 - 1
    old = F.logsigmoid(logits[t, idx] * signs)
    return (
        (idx + t * S).flatten(),
        signs.flatten(),
        old.flatten(),
        ((adv - adv.mean()) / (adv.std() + 1e-8)).flatten(),
        (adv + value).flatten(),
    )


def learn(suite, task, start, critic0, draws, fallback=None):
    actor = copy.deepcopy(start)
    critic = copy.deepcopy(critic0)
    params = [*actor.parameters(), *critic.parameters()]
    opt = torch.optim.Adam(params, lr=0.005, eps=1e-5)
    x = suite.x[task].flatten(0, 1)
    initial = float(act_score(suite, actor, [task])[0])
    score = initial
    k = 0
    while k < CAP and score < TARGET:
        if k == PATIENCE and fallback is not None:
            # Preserve the total budget and continue at the next unused draws.
            actor.load_state_dict(fallback.state_dict())
            critic.load_state_dict(critic0.state_dict())
            opt = torch.optim.Adam(params, lr=0.005, eps=1e-5)
            score = float(act_score(suite, actor, [task])[0])
            if score >= TARGET:
                break
        ids, a, old, adv, y = rollout(suite, task, actor, critic, draws, k)
        for _ in range(EPOCHS):
            logit = actor(x).flatten()[ids]
            ratio = (F.logsigmoid(a * logit) - old).exp()
            objective = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
            entropy = (F.softplus(logit) - logit * logit.sigmoid()).mean()
            loss = (
                -objective
                - 0.01 * entropy
                + 0.5 * (critic(x).flatten()[ids] - y).square().mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 0.5)
            opt.step()
        k += 1
        score = float(act_score(suite, actor, [task])[0])
    return actor, k, initial, score


@torch.no_grad()
def pack(base, actor, rank=RANK):
    patch = {}
    for name, w in actor.state_dict().items():
        diff = w - base.state_dict()[name]
        if diff.ndim == 2 and min(diff.shape) > rank:
            u, s, v = torch.linalg.svd(diff, full_matrices=False)
            patch[name + ".left"] = (u[:, :rank] * s[:rank]).contiguous()
            patch[name + ".right"] = v[:rank].clone().contiguous()
        else:
            patch[name] = diff
    return patch


@torch.no_grad()
def unpack(base, patch):
    net = copy.deepcopy(base)
    for name, w in net.named_parameters():
        w.add_(
            patch[name]
            if name in patch
            else patch[name + ".left"] @ patch[name + ".right"]
        )
    return net


def sleep(suite, old, new, seen):
    if len(seen) == 1:
        return new
    # Label each possible observation using yesterday's shared pilot on past
    # tasks and today's specialist on the newest one. No simulator or rewards.
    x = suite.x[seen].flatten(1, 2)
    with torch.no_grad():
        target = torch.cat([old(x[:-1]), new(x[-1:])]).detach()
    shared = copy.deepcopy(old)
    opt = torch.optim.Adam(shared.parameters(), lr=0.006)
    for i in range(REPLAY):
        z = shared(x)
        loss = (z - target).square().mean() + F.binary_cross_entropy_with_logits(
            z, target.sigmoid()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return shared


def size(weights):
    return sum(w.numel() * w.element_size() for w in weights.values())


@torch.no_grad()
def choose(suite, task, base, memory, seed):
    """Use only realized rewards, with identical external shocks per candidate."""
    if not memory:
        return base, 0
    options = [base, *memory.values()]
    gen = torch.Generator().manual_seed(139000 + seed * 100 + task)
    state = torch.randint(S, (TRIALS,), generator=gen).expand(len(options), -1)
    shocks = torch.randint(S, (H, TRIALS), generator=gen)
    policies = torch.stack([net(suite.x[task]).squeeze(-1) > 0 for net in options])
    rows = torch.arange(len(options))[:, None]
    ret = torch.zeros(len(options), TRIALS)
    for t in range(H):
        action = policies[rows, t, state].long()
        ret += suite.reward[task, state, action, shocks[t]]
        state = suite.nxt[task, state, action, shocks[t]]
    return options[ret.mean(1).argmax().item()], len(options) * TRIALS * H


def sequence(suite, base, critic, order, method, draws, seed):
    retry = method in ("restart", "rank4_restart")
    if retry:
        method = "rank4" if method == "rank4_restart" else "library"
    memory = {}
    current = base
    records = []
    retention = np.full((N, N), np.nan)
    for pos, task in enumerate(order):
        task = int(task)
        seen = order[: pos + 1].tolist()
        sister = task ^ 1
        tick = time.perf_counter()
        probes = 0
        if method == "probe":
            start, probes = choose(suite, task, base, memory, seed)
        elif method == "scratch":
            start = base
        elif method in ("library", "rank4"):
            start = memory.get(sister, base)
            if method == "rank4" and sister in memory:
                start = unpack(base, start)
        else:
            start = current
        before = time.perf_counter()
        actor, k, init, score = learn(
            suite,
            task,
            start,
            critic,
            draws[task],
            base if retry and sister in memory else None,
        )
        after = time.perf_counter()
        if method == "sleep":
            current = sleep(suite, current, actor, seen)
        elif method == "latest":
            current = actor
        else:
            memory[task] = pack(base, actor) if method == "rank4" else actor
        finish = time.perf_counter()
        if method in ("scratch", "library", "rank4", "probe"):
            for j in seen:
                policy = unpack(base, memory[j]) if method == "rank4" else memory[j]
                retention[pos, j] = act_score(suite, policy, [j])[0]
            stored = (
                (size(base.state_dict()) + sum(size(m) for m in memory.values()))
                if method == "rank4"
                else len(memory) * size(base.state_dict())
            )
        else:
            retention[pos, seen] = act_score(suite, current, seen)
            stored = size(base.state_dict())
        records.append(
            [
                task,
                k,
                init,
                score,
                before - tick,
                after - before,
                finish - after,
                stored,
                sister in seen,
                probes,
            ]
        )
    return np.array(records), retention


def block(out, seed, methods):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    suite = Suite(torch.device("cpu"))
    base = make_net(suite.dim)
    critic = make_net(suite.dim, 1.0)
    draws = [streams(seed, t) for t in range(N)]
    orders = sequences(seed)
    # Pay first-call overhead outside the timers.
    learn(suite, 0, base, critic, draws[0])
    scores = np.empty((len(methods), N, N, 10))
    history = np.empty((len(methods), N, N, N))
    for i, order in enumerate(orders):
        for j in np.roll(np.arange(len(methods)), i + seed):
            scores[j, i], history[j, i] = sequence(
                suite, base, critic, order, methods[j], draws, seed
            )
        if i in (0, 4, 9):
            print(
                seed,
                "order",
                i,
                "updates",
                np.round(scores[:, i, :, 1].mean(-1), 1),
                "retained",
                np.round(history[:, i, -1].mean(-1), 2),
                flush=True,
            )
    np.savez_compressed(
        out / f"sequence-{seed}.npz",
        scores=scores,
        history=history,
        order=orders,
        best=suite.best.numpy(),
        random=suite.random.numpy(),
    )


def run(out, seeds, workers, methods=METHODS):
    out.mkdir(parents=True, exist_ok=False)
    config = {
        "methods": methods,
        "seeds": seeds,
        "names": NAMES,
        "workers": workers,
        "steps": STEPS,
        "lanes": LANES,
        "horizon": H,
        "epochs": EPOCHS,
        "cap": CAP,
        "target": TARGET,
        "replay": REPLAY,
        "width": WIDTH,
        "rank": RANK,
        "torch": torch.__version__,
        "columns": [
            "task",
            "updates",
            "initial",
            "before_storage",
            "lookup_s",
            "train_s",
            "store_s",
            "bytes",
            "partner_seen",
            "probes",
        ],
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        jobs = [pool.submit(block, out, s, methods) for s in seeds]
        for j in jobs:
            j.result()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--followup-only", action="store_true")
    args = p.parse_args()
    if not args.followup_only:
        run(args.out, args.seeds, args.workers)
    run(args.out / "restart", RESTART_SEEDS, args.workers, RESTART_METHODS)
