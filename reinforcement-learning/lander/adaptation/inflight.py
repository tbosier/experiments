"""Use observed motion within a single flight. No optimizer or task cue."""

import argparse
from itertools import permutations
from pathlib import Path

import design as d
import numpy as np
import torch
from practice import FOLDER
from safetensors.torch import load_file, save_file
from worlds import GPU, SEEDS, TASKS, active, clock, make, starts

import lander_ppo as ll
from sequence import home, parent

BUTTONS = list(permutations((1, 2, 3)))


def pilot(path):
    net = ll.model(64, 4).to(GPU).eval()
    net.load_state_dict(load_file(path, device="cuda"))
    return net


def launch(envs, seeds):
    return np.stack([env.reset(seed=s)[0] for env, s in zip(envs, seeds, strict=True)])


def changes(trace):
    t = torch.as_tensor(np.stack(trace), device=GPU)
    return (t[1:] - t[:-1])[:, :, [2, 3, 5]].transpose(0, 1).contiguous()


@torch.no_grad()
def calibrate(root):
    path = root / "calibration.safetensors"
    if path.exists():
        return load_file(path, device="cuda")
    reference = []
    times = []
    for task in TASKS[:-1]:
        envs = [make(task) for _ in range(16)]
        t = clock()
        trace = [launch(envs, starts(task, "calibrate", 16))]
        for a in range(4):
            trace.append(np.stack([e.step(a)[0] for e in envs]))
        reference.append(changes(trace))
        times.append(clock() - t)
        for e in envs:
            e.close()
    home = reference[0].mean(0)
    result = {
        "keys": torch.stack([v[:, 0] for v in reference]),
        "engines": home[1:] - home[:1],
    }
    save_file(result, path)
    d.write(
        root / "calibration.json",
        {"seconds": times, "actions": [64] * 4, "sha": d.sha(path)},
    )
    return result


class Brake:
    def __init__(self, ref, n):
        self.fall = ref["keys"][0, :, 1].mean()
        self.thrust = ref["engines"][1, 1]
        self.acc = self.fall + self.thrust
        self.budget = torch.tensor([[1.0, 8.0]], device=GPU).repeat(n, 1)
        self.total = self.budget * torch.stack([self.fall, self.thrust])
        self.previous = None

    def choose(self, x, actor):
        if self.previous is not None:
            last, cmd = self.previous
            ok = (
                (last[:, 1] > 0.08)
                & (last[:, 4].abs() < 0.65)
                & (last[:, 6:].sum(1) == 0)
                & (x[:, 6:].sum(1) == 0)
            )
            dv = x[:, 3] - last[:, 3]
            inferred = (dv - self.total[:, 0] / self.budget[:, 0]) / last[
                :, 4
            ].cos().clamp_min(0.5)
            use = torch.stack([ok & (cmd == 0), ok & (cmd == 2)], 1)
            self.total += use * torch.stack([dv, inferred], 1)
            self.budget += use
        acc = (self.total / self.budget).sum(1)
        ratio = (self.acc / acc.clamp_min(0.001)).sqrt().clamp(0.8, 1.6)
        obs = x.clone()
        obs[:, 3] += obs[:, 3].clamp_max(0) * (ratio - 1)
        act = actor(obs).argmax(1)
        self.previous = (x, act)
        return act, ratio


def match(ref, delta):
    # No ground truth or simulator property enters this function.
    perms = torch.tensor(BUTTONS, device=GPU)
    expected = ref["engines"][perms - 1]
    measured = delta[:, 1:] - delta[:, :1]
    loss = (expected[None] - measured[:, None]).square().sum((-1, -2))
    mapping = perms[loss.argmin(1)]
    lookup = torch.cat([torch.zeros_like(mapping[:, :1]), mapping], 1)
    return lookup


def retrieve(ref, delta):
    distance = (ref["keys"][None] - delta[:, None, :1]).square().sum(-1)
    return distance.amin(2).argmin(1)


def identities(n):
    return np.tile(np.arange(4), (n, 1))


def wiring(pattern, n):
    mapping = identities(n)
    if pattern == "swap":
        mapping[:, 1:] = [3, 2, 1]
    elif pattern == "shuffle":
        assert n % 6 == 0
        k = np.random.default_rng(612609).permutation(np.arange(n) % 6)
        mapping[:, 1:] = np.array(BUTTONS)[k]
    else:
        assert pattern == "normal"
    return mapping


@torch.no_grad()
def fly(envs, seeds, policies, ref, mode, layout=None, trace=False):
    n = len(envs)
    real = identities(n) if layout is None else layout
    inverse = torch.as_tensor(identities(n), device=GPU)
    if mode == "oracle":
        inverse = torch.as_tensor(real, device=GPU).argsort(1)
    rows = torch.arange(n, device=GPU)
    route = torch.full((n,), len(policies) - 1, device=GPU, dtype=torch.long)
    braking = Brake(ref, n) if mode == "brake" else None
    probe = mode in ("probe", "infer", "route")
    state = launch(envs, seeds)
    stats = np.zeros((n, 3))
    active = set(range(n))
    first = []
    tags = {}
    track = []
    step = 0
    while active:
        if probe and step <= 4:
            first.append(state.copy())
        x = torch.as_tensor(state, device=GPU)
        if probe and step < 4:
            action = [step] * n
        else:
            if probe and step == 4:
                delta = changes(first)
                if mode == "infer":
                    estimate = match(ref, delta)
                    tags["estimated"] = estimate.cpu().tolist()
                    tags["correct"] = (
                        (estimate == torch.as_tensor(real, device=GPU))
                        .all(1)
                        .cpu()
                        .tolist()
                    )
                    inverse = estimate.argsort(1)
                if mode == "route":
                    route = retrieve(ref, delta)
                    tags["choice"] = route.tolist()
            if braking is not None:
                act, ratio = braking.choose(x, policies[0])
                if step in (16, 64):
                    tags[str(step)] = ratio.cpu().tolist()
            elif mode == "route":
                logits = torch.stack([p(x) for p in policies], dim=1)
                act = logits[rows, route].argmax(1)
            else:
                act = policies[-1](x).argmax(1)
            action = inverse[rows, act].tolist()
        if trace:
            track.append(np.column_stack((state[:, :6], action)).astype(np.float32))
        for i in tuple(active):
            s, r, done, trunc, _ = envs[i].step(int(real[i, action[i]]))
            state[i] = s
            stats[i, 0] += r
            stats[i, 1] += 1
            if done or trunc:
                stats[i, 2] = int(done and r == 100)
                active.remove(i)
        step += 1
    return {"scores": stats.tolist(), **tags}, track


def library(root, seed):
    paths = [home(seed, False)] + [parent(root, seed, "series", n) for n in (1, 2, 3)]
    return paths, [pilot(p) for p in paths]


def identify(root, seed, ref, policies):
    # The oracle reaches exactly the unaltered trajectory by cancelling
    # each permutation. Store that common control just once.
    out = root / str(seed) / "wiring"
    out.mkdir(exist_ok=True, parents=True)
    path = out / "result.json"
    if path.exists():
        return
    envs = [make("both") for _ in range(36)]
    seeds = starts("both", "probe", 36)
    result = {}
    traces = {}
    for pattern in ("normal", "swap", "shuffle"):
        mapping = wiring(pattern, 36)
        case = {"map": mapping.tolist()}
        for mode in ("frozen", "probe", "infer"):
            t = clock()
            data, track = fly(
                envs, seeds, [policies[-1]], ref, mode, mapping, trace=True
            )
            data["seconds"] = clock() - t
            case[mode] = data
            # Store the actual flight paths, sampled every other frame.
            for i, score in enumerate(data["scores"]):
                traces[f"{pattern}_{mode}_{i}"] = np.array(
                    [f[i] for f in track[: int(score[1]) : 2]], np.float32
                )
        result[pattern] = case
    provided, _ = fly(envs, seeds, [policies[-1]], ref, "oracle", wiring("shuffle", 36))
    np.testing.assert_array_equal(
        provided["scores"], result["normal"]["frozen"]["scores"]
    )
    np.savez(out / "flights.npz", **traces)
    d.write(path, result)
    for e in envs:
        e.close()
    print(
        seed,
        "identified",
        sum(result["shuffle"]["infer"]["correct"]),
        "/36",
        "landed",
        {
            m: int(np.array(result["shuffle"][m]["scores"])[:, 2].sum())
            for m in ("frozen", "probe", "infer")
        },
        flush=True,
    )


def control(root, seed, ref, policies):
    for task in TASKS:
        folder = root / str(seed) / task / "inflight"
        folder.mkdir(exist_ok=True, parents=True)
        path = folder / "result.json"
        if path.exists():
            continue
        envs = [make(task) for _ in range(32)]
        episodes = starts(task, "test", 32)
        data = {}
        with active(task):
            for mode in ("brake", "route", "probe"):
                t = clock()
                trial, _ = fly(envs, episodes, policies, ref, mode)
                trial["seconds"] = clock() - t
                data[mode] = trial
        d.write(path, data)
        for e in envs:
            e.close()
        print(
            seed,
            task,
            "first flights",
            {k: int(np.asarray(v["scores"])[:, 2].sum()) for k, v in data.items()},
            flush=True,
        )


def run(root, seeds):
    ll.configure()
    assert torch.cuda.is_available()
    ref = calibrate(root)
    for seed in seeds:
        _paths, policies = library(root, seed)
        identify(root, seed, ref, policies)
        control(root, seed, ref, policies)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=FOLDER)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    run(args.root, args.seeds)
