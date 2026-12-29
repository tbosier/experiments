"""Continue the six pairs of archived pilots on new landing conditions."""

import argparse
from pathlib import Path

import design as d
import numpy as np
import torch
import torch.nn.functional as F
from practice import FOLDER, dump, initialize, train
from safetensors.torch import load_file, save_file
from worlds import GPU, SEEDS, VISITS, World, active, clock

import lander_ppo as ll

ARCHIVE = Path(__file__).resolve().parent.parent / "causal"
DIRECT = ("direct", "direct_effect")
SEQUENCE = ("series", "series_effect", "sleep", "sleep_effect")
FINAL = (*DIRECT, "plain_to_effect", "effect_to_plain", *SEQUENCE, "mixed")


def home(seed, kind):
    name = "effect_effect" if kind else "plain_plain"
    folder = ARCHIVE / "results" / str(seed) / name
    if not folder.exists():
        folder = folder.parent / ("effect_plain" if kind else "plain_effect")
        assert len(d.read(folder / "result.json")["curve"]) == 1
    return folder / d.read(folder / "result.json")["curve"][-1]["file"]


def old_states(seed):
    """Match the earlier sleep study's broad and near-contact synthetic states."""
    g = torch.Generator(device=GPU).manual_seed(882900 + seed)
    z = torch.rand((256, 18), generator=g, device=GPU) * 2 - 1
    x, y, vx, vy, a, w, l, r, s, mode, contact = z[:, 7:].unbind(-1)
    scale = torch.where(mode > 0, 1.0, 0.2)
    near = (mode < 0) & (contact < 0)
    height = torch.where(near, 0.01 * s, (y + 1) * 0.75 * scale.square())
    return torch.stack(
        [
            x * 0.7 * scale,
            height,
            vx * 0.85 * scale,
            (vy - 0.25) * 0.9 * scale,
            a * 0.65 * scale,
            w * 0.9 * scale,
            (l > 0) & near,
            (r > 0) & near,
        ],
        -1,
    )


@torch.no_grad()
def record(actor, states):
    return torch.cat([states, actor(states)], 1).half()


class Sleep:
    def __init__(self, prior):
        self.prior = prior

    def __call__(self, learner, states, n, out, task, seed, exams):
        actor = learner.actor
        dump(actor, out / f"before-{n}.safetensors")
        t = clock()
        before = exams.score(actor, task, "test", 32).tolist() if n == 8 else None
        extra = clock() - t
        t = clock()
        gen = torch.Generator(device=GPU).manual_seed(998811 + seed + 500 * n)
        take = torch.randperm(len(states), device=GPU, generator=gen)[:256]
        newest = record(actor, states[take])
        older = torch.cat(self.prior).float()
        ix = torch.randint(len(older), (64, 128), device=GPU, generator=gen)
        iy = torch.randint(len(newest), (64, 128), device=GPU, generator=gen)
        inputs = torch.cat([older[ix], newest.float()[iy]], 1)
        target = (inputs[:, :, 8:] / 2).softmax(-1)
        opt = torch.optim.Adam(actor.parameters(), lr=0.0005, eps=1.0e-5, fused=True)
        for i in range(64):
            opt.zero_grad(set_to_none=True)
            loss = (
                -4
                * (F.log_softmax(actor(inputs[i, :, :8]) / 2, -1) * target[i])
                .sum(-1)
                .mean()
            )
            loss.backward()
            opt.step()
        duration = clock() - t
        save_file({"examples": newest.contiguous()}, out / f"memory-{n}.safetensors")
        return {
            "updates": n,
            "offline": 64,
            "n_prior": len(self.prior),
            "seconds": duration,
            "check_s": extra,
            "before": before,
        }


def home_memory(root, seed, effect):
    folder = root / str(seed) / "home" / ("sleep_effect" if effect else "sleep")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "memory.safetensors"
    source = home(seed, effect)
    if not (folder / "result.json").exists():
        actor = ll.model(64, 4).to(GPU)
        actor.load_state_dict(load_file(source, device="cuda"))
        t = clock()
        memo = record(actor, old_states(seed))
        cost = clock() - t
        save_file({"examples": memo}, path)
        d.write(
            folder / "result.json",
            {"seconds": cost, "source": d.sha(source), "memory": d.sha(path)},
        )
    info = d.read(folder / "result.json")
    assert info["source"] == d.sha(source) and info["memory"] == d.sha(path)
    return load_file(path, device="cuda")["examples"]


def history(root, seed, arm, completed):
    prior = [home_memory(root, seed, arm.endswith("effect"))]
    for stage in VISITS[:completed]:
        prior.append(
            load_file(
                root / str(seed) / stage / arm / "memory-8.safetensors", device="cuda"
            )["examples"]
        )
    return Sleep(prior)


class Rotate(World):
    """One dormant copy of each world per lane. Resume each after two updates."""

    def __init__(self, seed):
        self.pools = [World(seed, task) for task in VISITS]
        self.lane = np.arange(ll.TRAIN_ENVS)
        self.base = 0

    def use(self, t):
        self.active = [self.pools[(i + t) % 3] for i in self.lane]
        self.items = [p.items[i] for i, p in enumerate(self.active)]
        self.obs = np.stack([p.obs[i] for i, p in enumerate(self.active)])

    def reset(self, i):
        return self.active[i].reset(i)

    def save(self):
        for i, p in enumerate(self.active):
            p.obs[i] = self.obs[i]

    def close(self):
        for p in self.pools:
            p.close()


def mixture(root, seed, learner):
    folder = root / str(seed) / "mix" / "mixed"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "result.json"
    files = {}
    source = home(seed, False)
    if path.exists():
        data = d.read(path)
        assert data["source"] == d.sha(source)
        for k, v in data["hashes"].items():
            assert d.sha(folder / k) == v
        return
    world = Rotate(seed)
    times = []
    for k in range(24):
        if k % 8 == 0:
            weights = (
                load_file(source, device="cuda")
                if not k
                else learner.actor.state_dict()
            )
            learner.reset(seed, weights)
        t = clock()
        world.use(k)
        world.results = []
        batch = learner.pilot.rollout(world)
        world.save()
        learner.update(batch, None, k % 8)
        times.append(clock() - t)
        if (k + 1) % 8 == 0:
            file = folder / f"actor-{k + 1}.safetensors"
            dump(learner.actor, file)
            files[file.name] = d.sha(file)
    world.close()
    d.write(
        path, {"seed": seed, "source": d.sha(source), "hashes": files, "seconds": times}
    )
    print(seed, "mixture seconds", round(sum(times), 3), flush=True)


def parent(root, seed, name, position):
    if name == "mixed":
        return root / str(seed) / "mix" / "mixed" / "actor-24.safetensors"
    if name in SEQUENCE and position:
        last = VISITS[position - 1]
        prev = name
        if position == 1 and name.startswith("series"):
            prev = name.replace("series", "direct")
        return root / str(seed) / last / prev / "actor-8.safetensors"
    return home(
        seed,
        name == "effect_to_plain"
        or (name.endswith("effect") and name != "plain_to_effect"),
    )


def run(root, seeds, mode):
    learners, exams = initialize(root)
    for seed in seeds:
        if mode in ("all", "visits"):
            for i, task in enumerate(VISITS):
                names = (
                    [*DIRECT, *SEQUENCE] if i else [*DIRECT, "sleep", "sleep_effect"]
                )
                for name in names[:: 1 if seed % 2 else -1]:
                    s = (
                        history(root, seed, name, i)
                        if name.startswith("sleep")
                        else None
                    )
                    train(
                        root,
                        learners[name.endswith("effect")],
                        exams,
                        task,
                        seed,
                        name,
                        parent(root, seed, name, i),
                        s,
                    )
            mixture(root, seed, learners[False])
        if mode in ("all", "weak"):
            with active("weak"):
                # Rotate run order across seeds to vary clock conditions.
                for j in range(len(FINAL)):
                    name = FINAL[(j + (seed - 41) * 2) % len(FINAL)]
                    s = (
                        history(root, seed, name, 3)
                        if name.startswith("sleep")
                        else None
                    )
                    train(
                        root,
                        learners[name.endswith("effect")],
                        exams,
                        "weak",
                        seed,
                        name,
                        parent(root, seed, name, 3),
                        s,
                    )
    exams.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--mode", choices=("visits", "weak", "all"), default="all")
    parser.add_argument("--root", type=Path, default=FOLDER)
    args = parser.parse_args()
    run(args.root, args.seeds, args.mode)
