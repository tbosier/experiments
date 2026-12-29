"""Both lesson types on CUDA using identical state, action and update tapes."""

import ast
import operator
import time
from pathlib import Path

import design as d
import effects
import numpy as np
import torch
from safetensors.torch import load_file, save_file

import lander_drills as drill
import lander_ppo as ll
import return_drills as sim

DEVICE = "cuda"
PLAN = d.read(d.ROOT.parent / "curriculum.json")["proposal"]
N = 32
T = 64


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = fn()
    return graph, result


class Drill:
    def __init__(self, name, causal):
        self.name, self.causal = name, causal
        self.outputs = 3 if name == "steering" else 2
        spec = PLAN[name]

        def vec(x):
            return torch.tensor(x, dtype=torch.float32, device=DEVICE)

        self.mask = vec([s in spec["inputs"] for s in drill.OBS])
        self.lo = vec(
            [
                -spec["x"],
                spec["y_min"],
                -spec["vx"],
                spec["vy_min"],
                -spec["a"],
                -spec["w"],
            ]
        )
        self.span = (
            vec(
                [
                    spec["x"],
                    spec["y_max"],
                    spec["vx"],
                    spec["vy_max"],
                    spec["a"],
                    spec["w"],
                ]
            )
            - self.lo
        )
        # Keep scalar constants on-device during CUDA graph capture.
        self.reward = drill.arithmetic(
            spec["reward"],
            {
                "abs": (torch.abs, 1),
                "min": (lambda ceiling, y: torch.clamp_max(y, ceiling), 2),
                "clip": (torch.clamp, 3),
            },
            {
                ast.Add: operator.add,
                ast.Sub: operator.sub,
                ast.Mult: operator.mul,
                ast.Div: operator.truediv,
            },
        )
        self.test = sim.starts(spec, DEVICE, 97400 + self.outputs)
        self.actor, self.critic = self.fresh(59)
        self.params = [*self.actor.parameters(), *self.critic.parameters()]
        self.lr = vec(0.002)
        self.opt = torch.optim.Adam(
            self.params, lr=self.lr, fused=True, capturable=True, eps=1e-5
        )
        self.tape = torch.rand((T + 1, N, 8), device=DEVICE)
        self.state = self.resets()[0].clone()
        self.age = torch.zeros(N, dtype=torch.int32, device=DEVICE)
        self.order = torch.arange(T * N, device=DEVICE)
        self.correction = torch.zeros(T * N, self.outputs, device=DEVICE)
        self.roll, self.batch = capture(self.rollout)
        self.learn, _ = capture(self.epoch)
        self.exam, self.score = capture(self.evaluate)

    def fresh(self, seed):
        torch.manual_seed(98031 + seed + 7000 * self.outputs)
        with torch.device(DEVICE):
            return ll.model(32, self.outputs), ll.model(32, 1)

    def resets(self):
        x = self.lo + self.span * self.tape[:, :, :6]
        landed = self.tape[:, :, 6] < 0.05
        x[:, :, 1] = torch.where(landed, 0.001, x[:, :, 1])
        return torch.cat([x, landed[:, :, None].expand(-1, -1, 2)], -1)

    @torch.no_grad()
    def evaluate(self):
        x = self.test
        live = torch.ones(len(x), device=DEVICE, dtype=torch.bool)
        total = torch.zeros(len(x), device=DEVICE)
        for _ in range(T):
            command = self.actor(x * self.mask).argmax(-1)
            x, reward, done = sim.step(x, command, self.name, self.reward)
            total += reward * live
            live = live & ~done
        return total

    @torch.no_grad()
    def rollout(self):
        x = self.state
        age = self.age
        resets = self.resets()
        log = []
        for t in range(T):
            obs = x * self.mask
            lp = self.actor(obs).log_softmax(-1)
            act = (lp.exp().cumsum(1)[:, :-1] < self.tape[t, :, 7:8]).sum(-1)
            next_x, reward, contact = sim.step(x, act, self.name, self.reward)
            age = age + 1
            done = contact | (age >= T)
            log.append((obs, act, lp, reward, done, next_x * self.mask))
            x = torch.where(done[:, None], resets[t + 1], next_x)
            age = torch.where(done, 0, age)
        self.state.copy_(x)
        self.age.copy_(age)
        obs, act, lp, reward, done, after = [
            torch.stack(v) for v in zip(*log, strict=True)
        ]
        v = self.critic(obs).squeeze(-1)
        last = self.critic(x * self.mask).squeeze(-1)
        future = torch.cat([v[1:], last[None]], 0)
        live = (~done).float()
        delta = reward + 0.985 * live * future - v
        carry = torch.zeros_like(last)
        adv = torch.empty_like(delta)
        for t in reversed(range(T)):
            carry = delta[t] + 0.985 * 0.95 * live[t] * carry
            adv[t] = carry
        old = lp.gather(-1, act[..., None]).squeeze(-1)
        advantage = (adv - adv.mean()) / (adv.std() + 1.0e-8)
        return tuple(
            t.flatten(0, 1)
            for t in (obs, act, old, adv + v, advantage, lp.exp(), after)
        )

    def epoch(self):
        obs, act, old, returns, adv, prior, _ = self.batch
        for idx in self.order.split(128):
            x = obs[idx]
            logs = self.actor(x).log_softmax(1)
            pi = effects.objective(
                logs,
                act[idx],
                old[idx],
                adv[idx],
                self.correction[idx] if self.causal else None,
                prior[idx] if self.causal else None,
            )
            value = (self.critic(x).squeeze(1) - returns[idx]).square().mean()
            loss = pi + 0.5 * value + 0.015 * (logs.exp() * logs).sum(1).mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.params, 0.5)
            self.opt.step()

    def reset(self, seed):
        actor, critic = self.fresh(seed)
        self.actor.load_state_dict(actor.state_dict())
        self.critic.load_state_dict(critic.state_dict())
        for state in self.opt.state.values():
            for buf in state.values():
                buf.zero_()
        self.generator = torch.Generator(device=DEVICE).manual_seed(
            440102 + seed + self.outputs * 800
        )
        self.tape.uniform_(generator=self.generator)
        self.state.copy_(self.resets()[0])
        self.age.zero_()

    def train(self, seed, folder, interval=4):
        self.reset(seed)
        saves = []
        metrics = []
        fitted = []
        durations = []
        for n in range(d.PRACTICE + 1):
            if n % interval == 0:
                self.exam.replay()
                metrics.append(self.score.clone())
                model = {k: v.clone() for k, v in self.actor.state_dict().items()}
                model["0.weight"] *= self.mask
                saves.append(model)
            if n == d.PRACTICE:
                break
            t = clock()
            self.tape.uniform_(generator=self.generator)
            self.roll.replay()
            if self.causal:
                obs, act, _, _, adv, p, after = self.batch
                cv, estimate = effects.contrasts(obs, act, p, adv, after)
                self.correction.copy_(cv)
                fitted.append(estimate)
            self.lr.fill_(0.002 * (1 - 0.6 * n / d.PRACTICE))
            for _ in range(8):
                self.order.copy_(
                    torch.randperm(T * N, device=DEVICE, generator=self.generator)
                )
                self.learn.replay()
            durations.append(clock() - t)
        params = {k: torch.stack([s[k] for s in saves]) for k in saves[0]}
        assert all(torch.isfinite(v).all() for v in params.values())
        save_file(params, folder / (self.name + ".safetensors"))
        results = {"scores": torch.stack(metrics).cpu().numpy(), "seconds": durations}
        if fitted:
            results["effects"] = torch.stack(fitted).cpu().numpy()
        np.savez_compressed(folder / (self.name + ".npz"), **results)
        return sum(durations)


def combine(folder, index):
    pieces = []
    for name, n in [("steering", 3), ("throttle", 2)]:
        with torch.device(DEVICE):
            piece = ll.model(32, n)
        piece.load_state_dict(
            {
                k: v[index]
                for k, v in load_file(
                    folder / (name + ".safetensors"), device=DEVICE
                ).items()
            }
        )
        pieces.append((piece, PLAN[name]))
    with torch.device(DEVICE):
        net = ll.model(64, 4)
    t = clock()
    pilot = drill.fuse(net, pieces)
    return pilot, clock() - t


def main(root):
    ll.configure()
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires CUDA")
    t = clock()
    trainers = {
        (name, kind): Drill(name, kind == "effect")
        for name in sim.LESSONS
        for kind in d.LEARNERS
    }
    capture_s = clock() - t
    print("CUDA graphs", capture_s, flush=True)
    for i, seed in enumerate(d.SEEDS):
        for arm in d.LEARNERS[:: 1 if i % 2 == 0 else -1]:
            folder = root / str(seed) / ("drill_" + arm)
            folder.mkdir(exist_ok=True, parents=True)
            if (folder / "result.json").exists():
                for name, h in d.read(folder / "result.json")["files"].items():
                    assert d.sha(folder / name) == h
                continue
            times = {
                name: trainers[name, arm].train(seed, folder) for name in sim.LESSONS
            }
            half, _ = combine(folder, 3)
            full, times["merge"] = combine(folder, 6)
            save_file(half.state_dict(), folder / "half.safetensors")
            save_file(full.state_dict(), folder / "combined.safetensors")
            files = {
                p.name: d.sha(p)
                for p in sorted(folder.glob("*"))
                if p.suffix in (".safetensors", ".npz")
            }
            d.write(
                folder / "result.json",
                {
                    "seed": seed,
                    "arm": arm,
                    "times": times,
                    "files": files,
                    "capture_s": capture_s,
                },
            )
            print(seed, arm, times, flush=True)


if __name__ == "__main__":
    main(Path("runs/main"))
