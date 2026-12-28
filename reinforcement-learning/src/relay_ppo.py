"""Independent PPO replicas rolled out together on one GPU for Drift Relay."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from relay_fuse import ARMS, assemble, forward, fresh, layout, read_plan, stack
from relay_plan import ROOT, SOURCES
from relay_world import RADIUS, TEST, VALIDATION, courses, evaluate, training_world

LANES = 64
STEPS = 32
BATCH = LANES * STEPS
MINI = 512
EPOCHS = 5
STRIDE = 8192
BUDGET = 262144
TARGET = 10
GAMMA = 0.99
LAMBDA = 0.95
ENTROPY = 0.005


def paired_draws(seeds, arms, n, device):
    # The streams for one seed are identical for all plans, including when
    # reproducing just one arm. The policies naturally visit different states.
    draws = []
    for s in seeds:
        rng = torch.Generator().manual_seed(412000 + s)
        draws.append(torch.rand((n, STEPS, LANES), generator=rng))
    uniforms = torch.stack(draws, dim=2).to(device)
    gens = [torch.Generator().manual_seed(519000 + s) for s in seeds]
    for u in uniforms:
        permutations = (
            torch.stack([torch.rand((EPOCHS, BATCH), generator=g) for g in gens], dim=1)
            .to(device)
            .argsort(dim=-1)
        )
        yield u.repeat(1, arms, 1), permutations.repeat(1, arms, 1)


@torch.no_grad()
def rollout(actor, critic, world, draws, shape):
    states, acts, old, rewards, ends = [], [], [], [], []
    for draw in draws:
        obs = world.obs()
        logit = forward(actor, obs, shape)
        pulse = draw < logit.sigmoid()
        r, done, _ = world.step(pulse)
        states.append(obs)
        acts.append(pulse)
        old.append(logit)
        rewards.append(r)
        ends.append(done)
    states = torch.stack(states, dim=1).flatten(1, 2)
    act = torch.stack(acts, dim=1).flatten(1, 2).float()
    old_logp = F.logsigmoid(torch.stack(old, dim=1).flatten(1, 2) * (2 * act - 1))
    values = forward(critic, states).view(len(states), len(draws), -1)
    last = forward(critic, world.obs())
    carry = torch.zeros_like(last)
    adv = torch.empty_like(values)
    for i in reversed(range(len(draws))):
        live = ~ends[i]
        delta = rewards[i] + GAMMA * live * last - values[:, i]
        carry = delta + GAMMA * LAMBDA * live * carry
        adv[:, i] = carry
        last = values[:, i]
    returns = (values + adv).flatten(1)
    adv = adv.flatten(1)
    adv = (adv - adv.mean(1, keepdim=True)) / (adv.std(1, keepdim=True) + 1e-8)
    return states, act, old_logp, adv, returns


@torch.no_grad()
def clip_replica_gradients(params):
    squares = sum(p.grad.square().flatten(1).sum(1) for p in params)
    scale = (0.5 / (squares.sqrt() + 1e-6)).clamp_max(1)[:, None, None]
    for p in params:
        p.grad.mul_(scale)


def update(actor, critic, opt, batch, perms, lr, shape):
    params = opt.param_groups[0]["params"]
    opt.param_groups[0]["lr"] = lr
    ids = torch.arange(len(batch[0]), device=batch[0].device)[:, None]
    for perm in perms:
        for idx in perm.split(MINI, dim=1):
            x, a, old, adv, returns = [item[ids, idx] for item in batch]
            z = forward(actor, x, shape)
            logp = F.logsigmoid(z * (2 * a - 1))
            ratio = (logp - old).exp()
            pi = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
            entropy = F.softplus(z) - z * z.sigmoid()
            value = (forward(critic, x) - returns).square()
            loss = (pi + 0.5 * value - ENTROPY * entropy).mean(dim=1).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            clip_replica_gradients(params)
            opt.step()


def initial(seeds, arms, plan, device):
    actor = stack([assemble(s, a, plan) for a in arms for s in seeds], device)
    critic = stack([fresh(s, (64, 64), True) for s in seeds] * len(arms), device)
    params = [*actor.values(), *critic.values()]
    for p in params:
        p.requires_grad_(True)
    return (
        actor,
        critic,
        torch.optim.Adam(params, lr=0.001, eps=1e-5, fused=device.type == "cuda"),
    )


def clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def run(
    folder, planfile, seeds, arms, budget, device, n_eval=128, n_test=512, radius=RADIUS
):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if budget < STRIDE or budget % STRIDE:
        raise ValueError("Budget needs to align with evaluation")
    plan = read_plan(planfile)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "run.json").exists():
        raise FileExistsError("Choose a fresh output folder")
    for name in ("wiring.json", "prompt.txt", "schema.json"):
        src = planfile.parent / name
        dest = folder / name
        if src.exists() and src.resolve() != dest.resolve():
            dest.write_bytes(src.read_bytes())
    shape = layout(plan)
    family = (len(arms), len(seeds))
    n = len(arms) * len(seeds)
    actor, critic, opt = initial(seeds, arms, plan, device)
    val = courses(n_eval, VALIDATION, device)
    test = courses(n_test, TEST, device)
    world = training_world(seeds, len(arms), LANES, budget, device, radius)
    rng = paired_draws(seeds, len(arms), budget // BATCH, device)
    results = []
    timings = []
    elapsed = 0
    step = 0
    start = clock(device)

    def assess(w, flights):
        return (
            evaluate(lambda x: forward(w, x, shape), n, flights, radius)
            .cpu()
            .numpy()
            .reshape(*family, -1)
        )

    seen = np.zeros(family, bool)
    first = {k: v.detach().clone() for k, v in actor.items()}
    initial_score = assess(actor, test)
    while True:
        if step % STRIDE == 0:
            scores = assess(actor, val)
            results.append(scores)
            avg = scores.mean(-1)
            timings.append(elapsed)
            if step:
                new = (avg >= TARGET) & (results[-2].mean(-1) >= TARGET) & ~seen
                idx = torch.tensor(new.ravel(), device=device)[:, None, None]
                for k, v in actor.items():
                    first[k] = torch.where(idx, v.detach(), first[k])
                seen |= new
            print(
                f"{step:6} {elapsed:5.2f}s",
                " ".join(
                    f"{name} {sc:.2f}"
                    for name, sc in zip(arms, avg.mean(1), strict=True)
                ),
                flush=True,
            )
            if step == budget:
                break
        tick = clock(device)
        draws, perms = next(rng)
        batch = rollout(actor, critic, world, draws, shape)
        update(
            actor, critic, opt, batch, perms, 0.001 * (1 - 0.75 * step / budget), shape
        )
        elapsed += clock(device) - tick
        step += BATCH
    if not all(torch.isfinite(v).all().item() for v in actor.values()):
        raise ValueError("Non-finite parameters")
    # For runs that never qualified, store the policy at the budget cap.
    idx = torch.tensor(seen.ravel(), device=device)[:, None, None]
    milestone = {k: torch.where(idx, v, actor[k].detach()) for k, v in first.items()}
    final_score = assess(actor, test)
    milestone_score = assess(milestone, test)
    seconds = clock(device) - start
    save_file(actor, folder / "final.safetensors")
    save_file(milestone, folder / "milestone.safetensors")
    np.savez_compressed(
        folder / "measurements.npz",
        validation=results,
        seconds=timings,
        initial=initial_score,
        final=final_score,
        milestone=milestone_score,
        qualified=seen,
    )
    meta = {
        "arms": arms,
        "seeds": seeds,
        "budget": budget,
        "stride": STRIDE,
        "target": TARGET,
        "radius": radius,
        "lanes": LANES,
        "steps": STEPS,
        "epochs": EPOCHS,
        "mini": MINI,
        "gamma": GAMMA,
        "gae": LAMBDA,
        "entropy": ENTROPY,
        "n_eval": n_eval,
        "n_test": n_test,
        "val_seed": VALIDATION,
        "test_seed": TEST,
        "hardware": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
        "torch": torch.__version__,
        "seconds": seconds,
        "train_seconds": elapsed,
    }
    (folder / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("All runs", seconds, "seconds including evaluations", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--plan", type=Path, default=ROOT / "relay/wiring.json")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=SOURCES, default=list(SOURCES)
    )
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--budget", type=int, default=BUDGET)
    p.add_argument("--radius", type=float, default=RADIUS)
    args = p.parse_args()
    run(
        args.out,
        args.plan,
        args.seeds,
        args.arms,
        args.budget,
        torch.device(args.device),
        radius=args.radius,
    )
