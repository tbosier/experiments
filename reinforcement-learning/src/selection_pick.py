"""Choose notes from past landing behavior before showing the next task."""

import argparse
from pathlib import Path

import torch

from selection_replay import (
    BATCH,
    GPU,
    OLD,
    SEEDS,
    back,
    clock,
    digest,
    dream,
    init,
    load,
    rng,
    save,
)

POOL = 4096
DRAWS = 5
BUDGETS = (16, 64, 256)


def features(net, x):
    h = x
    for k in (0, 2):
        h = (h @ net[f"{k}.weight"].T + net[f"{k}.bias"]).tanh()
    return h, h @ net["4.weight"].T + net["4.bias"]


@torch.no_grad()
def vulnerability(net, states, actions, gen):
    h = states
    for i in (0, 2):
        w = net[f"{i}.weight"]
        eps = torch.randn((16, *w.shape), device=w.device, generator=gen)
        perturbed = w + 0.05 * w.square().mean().sqrt() * eps
        h = (h @ perturbed.transpose(1, 2) + net[f"{i}.bias"]).tanh()
    out = h @ net["4.weight"].T + net["4.bias"]
    return (out.argmax(-1) != actions).float().mean(0)


def kernel(h, a):
    d = torch.pdist(h)
    sigma = d[d > 0].median().nan_to_num(nan=1.0)
    d2 = torch.cdist(h, h).square_()
    sim = d2.mul_(-0.5 / sigma.square()).exp_()
    sim.fill_diagonal_(1.0)
    sim.masked_fill_(a[:, None] != a[None, :], 0)
    return sim, sigma


def greedy(sim, weights, k):
    # Rows are candidates, columns are situations represented.
    best = torch.zeros_like(weights)
    taken = torch.zeros_like(weights, dtype=torch.bool)
    order = torch.empty(k, device=sim.device, dtype=torch.long)
    for i in range(k):
        gain = (sim - best).clamp_min_(0).mul_(weights).sum(1)
        idx = gain.masked_fill_(taken, -1).argmax().view(1)
        order[i : i + 1].copy_(idx)
        taken.scatter_(0, idx, True)
        best = torch.maximum(best, sim.index_select(0, idx)[0])
    return order


def balanced(act, perm):
    # Rank observations within each available class in a random order.
    # Interleave classes, naturally redistributing exhausted quotas.
    a = act[perm]
    groups = a[:, None] == torch.arange(4, device=a.device)
    ranks = groups.long().cumsum(0).gather(1, a[:, None]).squeeze(1)
    return perm[ranks.argsort(stable=True)]


@torch.no_grad()
def collect(net, seed):
    env = back.ll.Lander(3000 + seed, 16)
    frames = torch.empty(POOL, 8, device=GPU)
    episodes = 0
    try:
        for x in frames.split(16):
            x.copy_(torch.from_numpy(env.obs))
            _, done, _ = env.step(features(net, x)[1].argmax(-1).tolist())
            episodes += int(done.sum())
    finally:
        for world in env.items:
            world.close()
    return frames, episodes


def choose(folder, seed, source, teacher, full=True):
    meta = folder / f"{source}.json"
    if meta.exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    net = load(teacher)
    tick = clock()
    key = seed + (0 if source == "real" else 10000)
    if source == "real":
        x, count = collect(net, seed)
    else:
        _, fake = dream(POOL // BATCH, rng(4140000 + key), GPU)
        x = fake.view(-1, 8)
        count = 0
    collect_s = clock() - tick
    tick = clock()
    h, z = features(net, x)
    a = z.argmax(1)
    label_s = clock() - tick
    budgets = BUDGETS if full else (64,)
    n = max(budgets)
    times = {}
    orders = []
    for j in range(DRAWS):
        tick = clock()
        perm = torch.randperm(len(a), generator=rng(4150000 + key * 10 + j), device=GPU)
        times[f"uniform-{j}"] = clock() - tick
        orders.append(("uniform", j, perm[:n]))
        if full:
            tick = clock()
            order = balanced(a, perm)
            times[f"balanced-{j}"] = times[f"uniform-{j}"] + clock() - tick
            orders.append(("balanced", j, order[:n]))
    tick = clock()
    u = vulnerability(net, x, a, rng(4410000 + key))
    times["perturb"] = clock() - tick
    if full:
        tick = clock()
        orders.append(("unstable", 0, u.argsort(descending=True, stable=True)[:n]))
        times["unstable-0"] = times["perturb"] + clock() - tick
    tick = clock()
    sim, sigma = kernel(h, a)
    times["similarities"] = clock() - tick
    for method, w in [("coverage", torch.ones_like(u)), ("weighted", 1 + u)]:
        tick = clock()
        orders.append((method, 0, greedy(sim, w, n)))
        times[method + "-0"] = (
            clock()
            - tick
            + times["similarities"]
            + (times["perturb"] if method == "weighted" else 0)
        )
    # A pilot retains one prefix only. Here separate prefixes share a file for the audit.
    ids = torch.stack([p for _, _, p in orders])
    assert not (ids.sort(1).values.diff(dim=1) == 0).any()
    pool = torch.cat((x, z), -1).half()
    assert torch.isfinite(pool).all()
    sha = save(folder / f"{source}.safetensors", {"notes": pool[ids]})
    entries = []
    for j, (name, draw, p) in enumerate(orders):
        entries.append(
            {
                "method": name,
                "draw": draw,
                "index": j,
                "positions": p.tolist(),
                "vulnerability": u[p].tolist(),
            }
        )
    back.write(
        meta,
        {
            "seed": seed,
            "source": source,
            "actions": POOL if source == "real" else 0,
            "episodes": count,
            "teacher_sha": digest(teacher),
            "seed_key": key,
            "collection_s": collect_s,
            "label_s": label_s,
            "times": times,
            "sigma": sigma.item(),
            "peak_cuda": torch.cuda.max_memory_allocated(),
            "pool_action_counts": a.bincount(minlength=4).tolist(),
            "mean_vulnerability": u.mean().item(),
            "entries": entries,
            "sha": sha,
            "budgets": budgets,
        },
    )
    print(
        "Stored",
        seed,
        source,
        "pool counts",
        a.bincount(minlength=4).tolist(),
        "selection seconds",
        round(times["weighted-0"], 3),
        flush=True,
    )


def screen(out):
    for seed in SEEDS:
        for source in ("real", "synthetic"):
            choose(
                out / "screen" / str(seed),
                seed,
                source,
                OLD / f"external-{seed}/actor-0.safetensors",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    init()
    screen(args.out)
