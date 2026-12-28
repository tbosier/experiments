"""Paired discrete LunarLander-v3 benchmark. PPO for every policy, no demonstrations."""

import argparse
import concurrent.futures
import json
import multiprocessing
import os
import time
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn

OBS = ("x", "y", "vx", "vy", "a", "w", "l", "r")
PRE_STEPS = 2 * 49152
STRIDE = 32768
BUDGET = 18 * STRIDE
TRAIN_ENVS = 16
EVAL_SEEDS = list(range(332010, 332026))
FINAL_SEEDS = list(range(782110, 782210))
ROOT = Path(__file__).resolve().parent.parent


def configure():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def model(width, outputs):
    layers = nn.Sequential(
        nn.Linear(8, width),
        nn.Tanh(),
        nn.Linear(width, width),
        nn.Tanh(),
        nn.Linear(width, outputs),
    )
    for i in [0, 2, 4]:
        nn.init.orthogonal_(
            layers[i].weight, gain=2**0.5 if i < 4 else (0.01 if outputs > 1 else 1.0)
        )
        nn.init.zeros_(layers[i].bias)
    return layers


def envs(count):
    import gymnasium as gym

    return [gym.make("LunarLander-v3", disable_env_checker=True) for _ in range(count)]


class Lander:
    def __init__(self, seed, count):
        self.items = envs(count)
        self.base = seed * 1000000
        self.episode = np.zeros(count, dtype=int)
        self.obs = np.stack([self.reset(i) for i in range(count)])

    def reset(self, i):
        key = self.base + i + len(self.items) * self.episode[i]
        self.episode[i] += 1
        return self.items[i].reset(seed=int(key))[0]

    def step(self, a):
        rewards = np.empty(len(a), np.float32)
        end = np.zeros(len(a), bool)
        timeout = {}
        for i, (env, act) in enumerate(zip(self.items, a, strict=True)):
            x, r, terminal, truncated, _ = env.step(int(act))
            end[i] = terminal or truncated
            rewards[i] = r * 0.03
            if truncated and not terminal:
                timeout[i] = x
            self.obs[i] = self.reset(i) if end[i] else x
        return rewards, end, timeout


def advantages(rewards, values, done, last, gamma, lam):
    result = np.empty_like(rewards)
    carry = np.zeros_like(last)
    for t in range(len(rewards) - 1, -1, -1):
        live = ~done[t]
        delta = rewards[t] + gamma * live * last - values[t]
        carry = delta + gamma * lam * live * carry
        result[t] = carry
        last = values[t]
    return result


class PPO:
    def __init__(self, actor, critic, seed):
        self.actor = actor
        self.critic = critic
        self.params = [*actor.parameters(), *critic.parameters()]
        self.opt = torch.optim.Adam(self.params, eps=1.0e-5, lr=0.0006)
        self.rng = np.random.default_rng(seed)
        self.shuffle = torch.Generator().manual_seed(seed + 1)

    @torch.no_grad()
    def rollout(self, world, steps, gamma, lam):
        count = len(world.obs)
        x = np.empty((steps, count, 8), np.float32)
        a = np.empty((steps, count), np.int64)
        logp, val, rew = np.empty((3, steps, count), np.float32)
        done = np.empty((steps, count), bool)
        draws = self.rng.random((steps, count, 1))
        for t in range(steps):
            x[t] = world.obs
            state = torch.from_numpy(x[t])
            p = self.actor(state).softmax(-1).numpy()
            action = (p.cumsum(1)[:, :-1] < draws[t]).sum(1)
            a[t] = action
            logp[t] = np.log(p[np.arange(count), action].clip(1e-30))
            val[t] = self.critic(state)[:, 0].numpy()
            rew[t], done[t], timeout = world.step(action)
            if timeout:
                pred = self.critic(torch.from_numpy(np.stack(list(timeout.values()))))
                rew[t, list(timeout)] += gamma * pred[:, 0].numpy()
        last = self.critic(torch.from_numpy(world.obs))[:, 0].numpy()
        adv = advantages(rew, val, done, last, gamma, lam)
        return [
            torch.from_numpy(z.reshape(-1, *z.shape[2:]))
            for z in (x, a, logp, adv, val + adv)
        ]

    def train(self, batch, lr, entropy, epochs=6, size=256):
        x, a, old, adv, returns = batch
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        self.opt.param_groups[0]["lr"] = lr
        for _ in range(epochs):
            for idx in torch.randperm(len(x), generator=self.shuffle).split(size):
                z = x[idx]
                logs = self.actor(z).log_softmax(1)
                logp = logs.gather(1, a[idx, None]).squeeze(1)
                ratio = (logp - old[idx]).exp()
                pi = -torch.minimum(
                    ratio * adv[idx], ratio.clamp(0.8, 1.2) * adv[idx]
                ).mean()
                value = (self.critic(z).squeeze(1) - returns[idx]).square().mean()
                loss = pi + 0.5 * value + entropy * (logs.exp() * logs).sum(1).mean()
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.params, 0.5)
                self.opt.step()


@torch.no_grad()
def evaluate(actor, worlds, seeds):
    results = []
    for start in range(0, len(seeds), len(worlds)):
        chunk = seeds[start : start + len(worlds)]
        state = np.stack(
            [env.reset(seed=seed)[0] for seed, env in zip(chunk, worlds, strict=False)]
        )
        active = set(range(len(chunk)))
        stats = np.zeros((len(chunk), 3))
        while active:
            actions = actor(torch.from_numpy(state)).argmax(1).numpy()
            for i in tuple(active):
                x, r, d, t, _ = worlds[i].step(int(actions[i]))
                state[i] = x
                stats[i, 0] += r
                stats[i, 1] += 1
                if d or t:
                    stats[i, 2] = float(d and r == 100)
                    active.remove(i)
        results.extend(stats)
    return np.array(results)


def fit(seed, arm, out, budget):
    torch.set_num_threads(1)
    folder = out / f"{arm}-{seed}"
    folder.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(seed)
    actor = model(64, 4)
    critic = model(64, 1)
    start = time.perf_counter()
    if arm == "skills":
        from lander_drills import teach

        actor = teach(seed, folder, model, PPO)
    prior = time.perf_counter() - start
    agent = PPO(actor, critic, seed + 1984)
    world = Lander(seed, TRAIN_ENVS)
    trials = envs(len(EVAL_SEEDS))
    history = []
    timings = []
    elapsed = prior
    until = budget - (PRE_STEPS if arm == "skills" else 0)
    for progress in range(0, until + 1, 4096):
        if progress % STRIDE == 0:
            history.append(evaluate(actor, trials, EVAL_SEEDS))
            timings.append(elapsed)
            print(
                f"{arm} {seed} target {progress:6} score {history[-1][:, 0].mean():6.1f} land {history[-1][:, 2].mean():.0%} train {elapsed:.1f}s",
                flush=True,
            )
            np.savez(folder / "curve.npz", eval=history, seconds=timings, prior=prior)
        if progress == until:
            break
        tick = time.perf_counter()
        batch = agent.rollout(world, 256, 0.995, 0.97)
        agent.train(batch, lr=0.0007 * (1 - 0.75 * progress / budget), entropy=0.006)
        elapsed += time.perf_counter() - tick
    save_file(actor.state_dict(), folder / "policy.safetensors")
    final = evaluate(actor, trials, FINAL_SEEDS)
    for item in [*world.items, *trials]:
        item.close()
    np.savez(
        folder / "scores.npz", eval=history, seconds=timings, prior=prior, final=final
    )
    return arm, seed, final[:, 0].mean(), elapsed


def run(out, seeds, workers, arms, budget):
    configure()
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(s, a) for s in seeds for a in arms]
    start = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        futures = [pool.submit(fit, s, a, out, budget) for s, a in jobs]
        for job in concurrent.futures.as_completed(futures):
            print("Final", job.result(), flush=True)
    meta = {
        "seeds": seeds,
        "arms": arms,
        "budget": budget,
        "stride": STRIDE,
        "prerequisites": PRE_STEPS,
        "eval_seeds": EVAL_SEEDS,
        "final_seeds": FINAL_SEEDS,
        "seconds": time.perf_counter() - start,
        "workers": workers,
    }
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(41, 47)))
    p.add_argument(
        "--arms",
        nargs="+",
        default=["scratch", "skills"],
        choices=["scratch", "skills"],
    )
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--budget", type=int, default=BUDGET)
    cfg = p.parse_args()
    if cfg.budget < PRE_STEPS or cfg.budget % STRIDE:
        p.error("Budget must include the lessons and align with the evaluation stride")
    run(cfg.out, cfg.seeds, cfg.workers, cfg.arms, cfg.budget)
