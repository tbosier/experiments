"""Explore affine adaptations of a frozen pilot on a GPU flight approximation."""

import argparse
from pathlib import Path

import design as d
import numpy as np
import torch
from inflight import calibrate, fly, pilot
from practice import FOLDER, dump
from worlds import GPU, SEEDS, TASKS, active, clock, make, starts

import lander_ppo as ll
from sequence import home

BATCH, N, D, H, CHUNK, ROUNDS = 64, 32, 12, 240, 10, 16


def transform(g):
    # Adjust the interpretation of the six kinematic inputs. Leg observations
    # pass straight through. These coefficients specify a single affine map.
    A = torch.eye(8, device=GPU).repeat(len(g), 1, 1)
    b = torch.zeros((len(g), 8), device=GPU)
    A[:, :6, :6] = torch.diag_embed((0.35 * g[:, :6]).exp())
    A[:, 4, 0] = 0.27 * g[:, 6]
    A[:, 4, 2] = 0.35 * g[:, 7]
    A[:, 3, 1] = 0.18 * g[:, 8]
    b[:, 3] = 0.06 * g[:, 9]
    A[:, 4, 5] = 0.35 * g[:, 10]
    A[:, 2, 4] = 0.35 * g[:, 11]
    return A, b


@torch.no_grad()
def fold(actor, g):
    A, b = transform(g.reshape(1, -1))
    x = torch.randn(256, 8, device=GPU)
    expected = actor(x @ A[0].T + b[0])
    w = actor[0].weight
    actor[0].bias.add_(w @ b[0])
    w.copy_(w @ A[0])
    torch.testing.assert_close(actor(x), expected, atol=2.0e-5, rtol=1.0e-4)


class Batch:
    def __init__(self):
        self.actor = ll.model(64, 4).to(GPU)
        self.a = torch.eye(8, device=GPU).repeat(BATCH, 1, 1)
        self.b = torch.zeros(BATCH, 8, device=GPU)
        self.state = torch.zeros(BATCH, N, 8, device=GPU)
        self.live = torch.ones(BATCH, N, device=GPU, dtype=torch.bool)
        self.cost = torch.zeros(BATCH, N, device=GPU)
        self.steps = torch.zeros_like(self.cost)
        self.wind = torch.zeros(CHUNK, N, 7, device=GPU)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.segment()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.segment()

    @torch.no_grad()
    def segment(self):
        # All candidates see exactly the same starting states, winds and
        # dispersion within a generation. Kinematics use observation units.
        state = self.state
        live = self.live
        for k in range(CHUNK):
            obs = state @ self.a.transpose(1, 2) + self.b[:, None]
            action = self.actor(obs).argmax(2)
            fire = (action == 2).float()
            side = (action == 1).float() - (action == 3).float()
            x, y, vx, vy, a, w, l, r = state.unbind(-1)
            gravity, gust, spin, noise, slip, twist, jitter = self.wind[k].unbind(-1)
            push = fire * (0.046 + 0.023 * noise)
            horiz = fire * 0.017 * slip - side * (0.010 + 0.005 * twist)
            c, s = a.cos(), a.sin()
            nvx = vx + gust - 1.5 * push * s + horiz * c
            nvy = vy + gravity + push * c + horiz * s / 1.5
            nw = w + spin + side * (0.040 + 0.017 * twist + 0.002 * jitter)
            na = a + 0.05 * nw
            nx = x + 0.01 * nvx
            ny = y + 0.0225 * nvy
            hit = ny <= 0.035 * na.abs()
            off = nx.abs() >= 1
            done = (hit | off) & live
            # Prefer reaching level ground with little lateral motion,
            # modest descent speed, low rotation and controlled tilt.
            error = (
                1.8 * nx.abs()
                + 2.5 * nvx.abs()
                + 2.7 * nvy.abs()
                + 2.0 * na.abs()
                + 1.2 * nw.abs()
            )
            gentle = (
                (nx.abs() < 0.32)
                & (nvx.abs() < 0.18)
                & (nvy.abs() < 0.24)
                & (na.abs() < 0.27)
                & (nw.abs() < 0.32)
            )
            self.cost.add_(live * (0.002 + 0.003 * fire + 0.0003 * side.abs()))
            self.cost.add_(done * (error.clamp_max(12) + 5 * off - 1.5 * gentle))
            self.steps.add_(live)
            state = torch.stack([nx, ny, nvx, nvy, na, nw, l, r], -1)
            live = live & ~done
        self.state.copy_(state)
        self.live.copy_(live)

    @torch.no_grad()
    def search(self, actor, seed, varied):
        self.actor.load_state_dict(actor.state_dict())
        gen = torch.Generator(device=GPU).manual_seed(7740600 + seed)

        def rand(*sizes):
            return torch.rand(sizes, device=GPU, generator=gen) * 2 - 1

        t = clock()
        mu = torch.zeros(D, device=GPU)
        sigma = torch.full_like(mu, 0.8)
        paths = []
        actions = []
        objective = []
        time = torch.arange(H, device=GPU)[:, None]
        for _ in range(ROUNDS):
            candidates = (
                mu + sigma * torch.randn(BATCH, D, device=GPU, generator=gen)
            ).clamp(-2.5, 2.5)
            candidates[0] = mu
            candidates[1].zero_()
            A, b = transform(candidates)
            self.a.copy_(A)
            self.b.copy_(b)
            x, y, gv, wind, wx, wy = rand(6, N).unbind(0)
            self.state.zero_()
            self.state[:, :, 1] = 1.41
            self.state[:, :, 2] = x * 0.84
            self.state[:, :, 3] = y * 0.56 - 0.0267
            self.live.fill_(True)
            self.steps.zero_()
            self.cost.zero_()
            power = varied * (wind + 0.6).clamp(0, 1.3)
            g = -(10 + varied * (0.2 + 1.7 * gv)) * 0.002667

            def wave(offset):
                return torch.tanh(
                    (time * 0.020 + 10 * offset).sin()
                    + (time * 0.0314 + 15.7 * offset).sin()
                )

            gust = wave(wx) * power
            torque = wave(wy) * power
            wind_tape = torch.cat(
                [
                    torch.stack([g.expand(H, -1), 0.0125 * gust, 0.011 * torque], 2),
                    rand(H, N, 4),
                ],
                2,
            )
            for tape in wind_tape.split(CHUNK):
                self.wind.copy_(tape)
                self.graph.replay()
            loss = (self.cost + self.live * 9).mean(1)
            elite = candidates[loss.topk(10, largest=False).indices]
            mu = 0.2 * mu + 0.8 * elite.mean(0)
            sigma = (0.3 * sigma + 0.7 * elite.std(0)).clamp_min(0.09)
            actions.append(self.steps.sum())
            paths.append(mu)
            objective.append(torch.stack([loss[1], loss[0], loss.mean()]))
        seconds = clock() - t
        return mu, {
            "seconds": seconds,
            "actions": torch.stack(actions).long().tolist(),
            "loss": torch.stack(objective).tolist(),
            "path": torch.stack(paths).tolist(),
        }


def run(root, seeds):
    ll.configure()
    assert torch.cuda.is_available()
    ref = calibrate(root)
    start = clock()
    simulator = Batch()
    setup = clock() - start
    print("GPU model setup", setup, flush=True)
    for seed in seeds:
        folder = root / str(seed) / "dreams"
        folder.mkdir(parents=True, exist_ok=True)
        rec = folder / "result.json"
        if rec.exists():
            continue
        base = home(seed, False)
        policy = {"home": pilot(base)}
        training = {}
        for name in ("fixed", "varied")[:: 1 if seed % 2 else -1]:
            actor = pilot(base)
            mu, log = simulator.search(actor, seed, name == "varied")
            t = clock()
            fold(actor, mu)
            log["fold_s"] = clock() - t
            path = folder / f"{name}.safetensors"
            dump(actor, path)
            log["sha"] = d.sha(path)
            training[name] = log
            policy[name] = pilot(path)
        print(
            seed,
            "search",
            [
                (k, round(v["seconds"], 3), sum(v["actions"]))
                for k, v in training.items()
            ],
            flush=True,
        )
        tests = {}
        for task in TASKS:
            envs = [make(task) for _ in range(32)]
            tests[task] = {}
            with active(task):
                for name in ("home", "fixed", "varied", "varied_brake"):
                    model = policy[name.split("_")[0]]
                    t = clock()
                    scores, _ = fly(
                        envs,
                        starts(task, "extra", 32),
                        [model],
                        ref,
                        "brake" if name.endswith("_brake") else "frozen",
                    )
                    scores["seconds"] = clock() - t
                    tests[task][name] = scores
            for env in envs:
                env.close()
            print(
                seed,
                task,
                {
                    k: int(np.array(v["scores"])[:, 2].sum())
                    for k, v in tests[task].items()
                },
                flush=True,
            )
        d.write(
            rec,
            {
                "base": d.sha(base),
                "setup_s": setup,
                "training": training,
                "tests": tests,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=FOLDER)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    run(args.root, args.seeds)
