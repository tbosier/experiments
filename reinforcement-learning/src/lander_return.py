"""Revisit the real Gymnasium LunarLander-v3 after learning a second skill."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn

import lander_ppo as ll

ROOT = Path(__file__).resolve().parents[1]
MEMORY = ROOT / "relay/precision/sleep"
SEEDS = tuple(range(41, 47))
PRIOR = ("scratch", "steering", "throttle", "skills")
RETURN = ("external", "new_only", "replay")
ARMS = PRIOR + RETURN
STRIDE = 32768
LIMIT = 15 * STRIDE
BATCH = 4096
VAL = list(range(6734501, 6734517))
CONFIRM = list(range(6734701, 6734717))
TEST = list(range(6734901, 6734951))
TARGET = 200
PROTOCOL = "return-v1"


def load_pilot(folder, arm, seed, device, *, actions=None, sleep_steps=None):
    """Load a standalone landing actor at its measured endpoint or an earlier checkpoint."""
    sub = folder / f"{arm}-{seed}"
    meta = json.loads((sub / "result.json").read_text())
    if "selected" in meta:
        if sleep_steps is not None:
            raise ValueError("Specify actions for a PPO checkpoint")
        if actions is None:
            actions = meta["limit"] if meta["selected"] is None else meta["selected"]
        field, point = "actions", actions
    else:
        if actions is not None:
            raise ValueError("Specify sleep_steps for offline replay")
        field = "steps"
        point = meta["curve"][-1][field] if sleep_steps is None else sleep_steps
    row = next((r for r in meta["curve"] if r[field] == point), None)
    if row is None:
        raise ValueError(f"No saved checkpoint at {point} {field}")
    net = load_file(sub / row["file"], device=str(device))
    actor = ll.model(64, 4).to(device)
    actor.load_state_dict(projected(net) if "w0" in net else net)
    return actor


def clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def write(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def memory(name, seed, device):
    index = json.loads((MEMORY / "run.json").read_text())["seeds"].index(seed)
    return {
        k: v[index : index + 1].contiguous().clone()
        for k, v in load_file(
            MEMORY / f"{name}.safetensors", device=str(device)
        ).items()
    }


def projected(shared):
    # At landing the task cue is zero and the flight output is masked.
    active = {}
    for i, (n, m) in enumerate(((8, 64), (64, 64), (64, 4))):
        active[f"{2 * i}.weight"] = shared[f"w{i}"][0, :n, :m].T.contiguous()
        active[f"{2 * i}.bias"] = shared[f"b{i}"][0, 0, :m].clone()
    return active


def merge(active, shared):
    result = {k: v.clone() for k, v in shared.items()}
    for i in range(3):
        w = active[f"{2 * i}.weight"].T
        result[f"w{i}"][0, : w.size(0), : w.size(1)] = w
        result[f"b{i}"][0, 0, : w.size(1)] = active[f"{2 * i}.bias"]
    return result


def initial(arm, seed, device):
    torch.manual_seed(825000 + seed)
    actor, critic = ll.model(64, 4).to(device), ll.model(64, 1).to(device)
    folder = ROOT / "lander/skills" / f"skills-{seed}"
    if arm in ("replay", "new_only"):
        actor.load_state_dict(projected(memory(arm, seed, device)))
    elif arm == "external":
        actor.load_state_dict(
            load_file(folder / "policy.safetensors", device=str(device))
        )
    elif arm == "skills":
        actor.load_state_dict(
            load_file(folder / "combined.safetensors", device=str(device))
        )
    elif arm in ("steering", "throttle"):
        # Insert just the desired trained block. The other half remains random.
        # Remove the two cross-block connections, as in the original composition.
        full = load_file(folder / "combined.safetensors", device=str(device))
        half = slice(0, 32) if arm == "steering" else slice(32, 64)
        output = [1, 3] if arm == "steering" else [2]
        net = actor.state_dict()
        net["0.weight"][half] = full["0.weight"][half]
        net["0.bias"][half] = full["0.bias"][half]
        net["2.weight"][:32, 32:] = 0
        net["2.weight"][32:, :32] = 0
        net["2.weight"][half, half] = full["2.weight"][half, half]
        net["2.bias"][half] = full["2.bias"][half]
        net["4.weight"][:, half] = full["4.weight"][:, half]
        net["4.bias"][output] = full["4.bias"][output]
    elif arm != "scratch":
        raise ValueError(arm)
    return actor, critic


class Pilot:
    """GPU actor, value estimates, GAE, clipping and PPO. One Box2D driver."""

    def __init__(self, actor, critic, seed, device):
        self.actor, self.critic, self.device = actor, critic, device
        self.params = [*actor.parameters(), *critic.parameters()]
        self.opt = torch.optim.Adam(
            self.params, lr=0.0007, eps=1.0e-5, fused=device.type == "cuda"
        )
        self.draw = torch.Generator(device=device).manual_seed(134100 + seed)
        self.shuffle = torch.Generator(device=device).manual_seed(134600 + seed)

    @torch.no_grad()
    def rollout(self, world):
        dev = self.device
        n = len(world.obs)
        steps = BATCH // n
        states = torch.empty(steps, n, 8, device=dev)
        actions = torch.empty(steps, n, dtype=torch.long, device=dev)
        old = torch.empty(steps, n, device=dev)
        rewards = np.empty((steps, n), np.float32)
        done = np.empty((steps, n), bool)
        noise = torch.rand((steps, n, 1), generator=self.draw, device=dev)
        limits = []
        for t in range(steps):
            x = torch.as_tensor(world.obs, device=dev)
            lp = self.actor(x).log_softmax(1)
            a = (lp.exp().cumsum(1)[:, :3] < noise[t]).sum(1)
            states[t] = x
            actions[t] = a
            old[t] = lp.gather(1, a[:, None]).squeeze(1)
            rewards[t], done[t], timeout = world.step(a.tolist())
            limits.extend((t, i, v) for i, v in timeout.items())
        r = torch.as_tensor(rewards, device=dev)
        live = ~torch.as_tensor(done, device=dev)
        if limits:
            t, i, x = zip(*limits, strict=True)
            r[list(t), list(i)] += (
                0.995 * self.critic(torch.as_tensor(np.stack(x), device=dev)).flatten()
            )
        values = self.critic(states).squeeze(-1)
        last = self.critic(torch.as_tensor(world.obs, device=dev)).squeeze(-1)
        next_values = torch.cat((values[1:], last[None]), dim=0)
        delta = r + 0.995 * live * next_values - values
        factor = 0.995 * 0.97 * live
        adv = torch.empty_like(values)
        carry = torch.zeros_like(last)
        for t in reversed(range(steps)):
            carry = delta[t] + factor[t] * carry
            adv[t] = carry
        return [z.flatten(0, 1) for z in (states, actions, old, adv, adv + values)]

    def update(self, batch, progress):
        obs, actions, old, adv, returns = batch
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        self.opt.param_groups[0]["lr"] = 0.0007 * (1 - 0.75 * progress / ll.BUDGET)
        for _ in range(6):
            for idx in torch.randperm(
                BATCH, device=self.device, generator=self.shuffle
            ).split(256):
                x = obs[idx]
                lp = self.actor(x).log_softmax(1)
                ratio = (lp.gather(1, actions[idx, None]).squeeze(1) - old[idx]).exp()
                pi = -torch.minimum(
                    ratio * adv[idx], ratio.clamp(0.8, 1.2) * adv[idx]
                ).mean()
                v = (self.critic(x).squeeze(1) - returns[idx]).square().mean()
                loss = pi + 0.5 * v + 0.006 * (lp.exp() * lp).sum(1).mean()
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.params, 0.5)
                self.opt.step()


def evaluate(actor, worlds, seeds, device):
    def gpu(x):
        return actor(x.to(device)).cpu()

    return ll.evaluate(gpu, worlds, seeds)


def save_actor(folder, actor, seed, arm, moves, device):
    state = actor.state_dict()
    if arm in ("new_only", "replay"):
        state = merge(state, memory(arm, seed, device))
    path = folder / f"actor-{moves}.safetensors"
    save_file(state, path)
    restored = load_file(path, device=str(device))
    assert all(torch.equal(v, restored[k]) for k, v in state.items())
    return {
        "file": path.name,
        "weight_bytes": sum(v.nbytes for v in state.values()),
        "file_bytes": path.stat().st_size,
    }


def qualify(scores):
    return float(scores[:, 0].mean()) >= TARGET


def trial(root, seed, arm, worlds, device, limit):
    folder = root / f"{arm}-{seed}"
    folder.mkdir(exist_ok=True)
    out = folder / "result.json"
    spec = {
        "protocol": PROTOCOL,
        "seed": seed,
        "method": arm,
        "limit": limit,
        "device": str(device),
    }
    if out.exists():
        prev = json.loads(out.read_text())
        if any(prev[k] != v for k, v in spec.items()):
            raise ValueError(f"Different settings in {folder}")
        for row in prev["curve"]:
            path = folder / row["file"]
            if path.stat().st_size != row["file_bytes"]:
                raise ValueError(path)
        print("Reusing", seed, arm, flush=True)
        return
    tick = clock(device)
    actor, critic = initial(arm, seed, device)
    agent = Pilot(actor, critic, seed, device)
    setup_s = clock(device) - tick
    curve = []
    train_s = check_s = rollout_s = 0.0
    world = None
    selected = None
    for moves in range(0, limit + 1, BATCH):
        if moves % STRIDE == 0:
            tick = clock(device)
            first = evaluate(actor, worlds, VAL, device)
            second = (
                evaluate(actor, worlds, CONFIRM, device) if qualify(first) else None
            )
            passed = second is not None and qualify(second)
            check_s += clock(device) - tick
            if selected is None and passed:
                selected = moves
            row = {
                "actions": moves,
                "train_s": train_s,
                "rollout_s": rollout_s,
                "check_s": check_s,
                "pass": passed,
                "val": first.tolist(),
                "confirm": None if second is None else second.tolist(),
                **save_actor(folder, actor, seed, arm, moves, device),
            }
            if (
                moves == 0
                or moves == selected
                or moves == limit
                or (arm in RETURN and moves == STRIDE)
            ):
                row["test"] = evaluate(actor, worlds, TEST, device).tolist()
            curve.append(row)
            print(
                seed,
                arm,
                moves,
                round(first[:, 0].mean(), 1),
                "train",
                round(train_s, 2),
                "pass",
                passed,
                flush=True,
            )
            if selected is not None and (arm not in RETURN or moves >= STRIDE):
                break
        if moves == limit:
            break
        if world is None:
            world = ll.Lander(seed + 1100, ll.TRAIN_ENVS)
        tick = clock(device)
        batch = agent.rollout(world)
        rollout_s += clock(device) - tick
        agent.update(batch, moves)
        train_s += clock(device) - tick
    if world is not None:
        for env in world.items:
            env.close()
    write(out, {**spec, "setup_s": setup_s, "selected": selected, "curve": curve})


def run(folder, device, seeds, arms, limit):
    import Box2D
    import gymnasium

    ll.configure()
    if limit < STRIDE or limit % STRIDE or limit > LIMIT:
        raise ValueError("Invalid action cap")
    folder.mkdir(parents=True, exist_ok=True)
    settings = {
        "protocol": PROTOCOL,
        "env": "LunarLander-v3",
        "box2d": Box2D.__version__,
        "gymnasium": gymnasium.__version__,
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "CPU",
        "validation": VAL,
        "confirmation": CONFIRM,
        "test": TEST,
        "target": TARGET,
        "batch": BATCH,
        "stride": STRIDE,
        "limit": limit,
        "minibatch": 256,
        "epochs": 6,
    }
    config = folder / "config.json"
    if config.exists() and json.loads(config.read_text()) != settings:
        raise ValueError("Choose a fresh output folder")
    write(config, settings)
    worlds = ll.envs(25)
    a, c = initial("scratch", 41, device)
    warm = Pilot(a, c, 41, device)
    x = torch.zeros(BATCH, device=device)
    warm.update([torch.zeros(BATCH, 8, device=device), x.long(), x, x, x], 0)
    for seed in seeds:
        for arm in np.random.default_rng(76210 + seed).permutation(arms).tolist():
            trial(folder, seed, arm, worlds, device, limit)
    for env in worlds:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    p.add_argument("--limit", type=int, default=LIMIT)
    args = p.parse_args()
    run(args.folder, torch.device(args.device), args.seeds, args.arms, args.limit)
