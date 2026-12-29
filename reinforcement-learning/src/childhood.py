"""Measure transfer, task costs and retention in a counterbalanced series of quests."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

import child_agent as ca
from child_world import NAMES, PANELS, TOWNS, N, World, simulate

SEEDS = tuple(range(601, 613))
METHODS = ("scratch", "continuous", "child", "library", "sleep", "restart", "walk")
COLUMNS = (
    "initial",
    "updates",
    "actions",
    "met",
    "at_stop",
    "trained",
    "stored",
    "long_trip",
    "all_seen",
    "first_seen",
    "ferry",
    "bytes",
)


def clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def sequences(seeds):
    result = []
    for s in seeds:
        perm = np.random.default_rng(33833 + s).permutation(N)
        result.extend([np.roll(perm, i) for i in range(N)])
    return np.stack(result)


def setup(world, seeds):
    dev = world.device
    base = ca.initial(seeds, dev)
    rules = torch.stack(
        [
            torch.randint(
                2, (2 * N,), generator=torch.Generator().manual_seed(58733 + s)
            )
            for s in seeds
        ]
    ).to(dev)
    order = torch.tensor(sequences(seeds), device=dev)
    rows = torch.arange(len(order), device=dev)
    return base, rules, order, rows // N


def rotate(task):
    """Match environment streams by seed and town, even after order changes."""
    return torch.arange(len(task), device=task.device) // N * N + task


def select_trip(trip, idx):
    return type(trip)(
        *(v[idx] if isinstance(v, torch.Tensor) else v for v in vars(trip).values())
    )


class Suite:
    def __init__(self, world, rules):
        self.world = world
        self.rules = rules
        self.rows = torch.arange(len(rules), device=world.device)
        self.tasks = self.rows % N
        self.test = self.canonical(ca.TEST, 21316, 2)
        self.val = self.canonical(ca.VALID, 94733, 1)
        self.long = world.draw(
            torch.full_like(self.tasks, N + len(NAMES)),
            rules,
            ca.TEST,
            world.generator(38171),
            3,
        )
        self.lessons = [
            world.draw(
                torch.full_like(self.tasks, N + i),
                rules,
                ca.TEST,
                world.generator(21300 + i),
                2,
            )
            for i in range(len(NAMES))
        ]

    def canonical(self, batch, seed, split):
        return self.world.draw(
            self.tasks, self.rules, batch, self.world.generator(seed), split
        )

    def training(self, rng, idx):
        trip = self.world.draw(self.tasks, self.rules, ca.LANES, rng)
        coins = torch.rand(
            10, len(idx), ca.LANES, generator=rng, device=self.world.device
        )
        return select_trip(trip, idx), coins[:, idx]

    @torch.no_grad()
    def audit(self, w):
        p = ca.logits(w, self.world).argmax(-1)
        return torch.stack(
            [simulate(self.world, t, p)[0] for t in self.lessons + [self.long]], 1
        )

    @torch.no_grad()
    def retention(self, w, order):
        p = ca.logits(w, self.world).argmax(-1)
        return torch.stack(
            [
                simulate(self.world, select_trip(self.test, rotate(task)), p)[0]
                for task in order.T
            ],
            1,
        )


def train(suite, start, task, early, cap=ca.CAP, minimum=0):
    world = suite.world
    idx = rotate(task)
    val = select_trip(suite.val, idx)
    learner = ca.Learner(start, world)
    rng = world.generator(714788)
    scores = []
    best = ca.snapshot(start)
    counts = torch.zeros_like(learner.count)
    met = torch.zeros_like(task, dtype=torch.bool)
    used = torch.full_like(task, cap)
    # A batched GPU rollout keeps running through the cap for all rows. If stopping
    # early, discard every subsequent change, including all its rehearsal counts.
    for k in range(cap + 1):
        if k:
            trip, coins = suite.training(rng, idx)
            learner.update(trip, coins)
        if k % ca.CHECK == 0 or k == cap:
            score = ca.evaluate(learner.w, world, val)[0]
            scores.append(score)
            qualifies = (score >= ca.TARGET) & (k >= minimum)
            keep = (~met) & (qualifies | (k == cap))
            used = torch.where(keep, k, used)
            met |= qualifies
            with torch.no_grad():
                for key in best:
                    best[key] = torch.where(
                        keep[:, None, None], learner.w[key], best[key]
                    )
                counts = torch.where(keep[:, None], learner.count, counts)
    end, count = (best, counts) if early else (ca.snapshot(learner.w), learner.count)
    test = select_trip(suite.test, idx)
    at_stop = ca.evaluate(best, world, test)[0]
    trained = ca.evaluate(end, world, test)[0]
    steps = ca.LANES * (val.actions() // ca.VALID)
    assert torch.equal(count.sum(1).long(), (used if early else cap) * steps)
    return end, count, torch.stack(scores, 1), used, met, steps, at_stop, trained


def sequence(suite, order, method, starts, child_traces, early, minimum=0, export=None):
    world = suite.world
    source = {"scratch": "base", "continuous": "base", "walk": "walk"}.get(
        method, "child"
    )
    cur = starts[source]
    size = ca.bytes_per_agent(cur)
    memory = []
    report = []
    trajectory = []
    retained = []
    before = suite.audit(cur)
    replay = child_traces
    train_seconds = 0.0
    sleep_seconds = 0.0
    for pos, task in enumerate(order.T):
        tick = clock(world.device)
        if method in ("scratch", "restart"):
            cur = starts[source]
        if pos and method in ("library", "sleep"):
            cur = ca.retrieve(memory, ca.nearest(order, pos))
        w, count, hist, used, met, steps, at_stop, trained = train(
            suite, cur, task, early, minimum=minimum
        )
        train_seconds += clock(world.device) - tick
        if method in ("sleep", "replay"):
            tick = clock(world.device)
            replay = replay + ca.traces(world, w, count)
            w = ca.Sleep(w, world, replay).practice(ca.NIGHT)
            sleep_seconds += clock(world.device) - tick
        if method in ("library", "sleep"):
            memory.append(w)
        cur = w
        test = select_trip(suite.test, rotate(task))
        stored, parts = ca.evaluate(cur, world, test)
        long = ca.evaluate(cur, world, suite.long)[0]
        prior = suite.retention(cur, order[:, : pos + 1])
        retained.append(
            torch.nn.functional.pad(prior, (0, N - pos - 1), value=float("nan"))
        )
        copies = (
            pos + 1
            if method in ("scratch", "library", "sleep")
            else pos + 2
            if method == "restart"
            else 1
        )
        cost = size * copies
        if method in ("sleep", "replay"):
            cost += replay[0].nbytes
        report.append(
            torch.stack(
                [
                    hist[:, 0],
                    used,
                    used * steps,
                    met,
                    at_stop,
                    trained,
                    stored,
                    long,
                    prior.mean(1),
                    prior[:, 0],
                    parts[:, -1],
                    torch.full_like(task, cost),
                ],
                1,
            )
        )
        trajectory.append(hist)
    if export is not None:
        # Save one standalone policy per seed. Replay and previous town networks
        # are deliberately left out of the export.
        save_file({k: v[::N].contiguous() for k, v in cur.items()}, export)
    return {
        "summary": torch.stack(report, 1).cpu().numpy(),
        "curves": torch.stack(trajectory, 1).cpu().numpy(),
        "retention": torch.stack(retained, 1).cpu().numpy(),
        "before": before.cpu().numpy(),
        "after": suite.audit(cur).cpu().numpy(),
        "train_seconds": train_seconds,
        "sleep_seconds": sleep_seconds,
    }


def run(out, seeds, device, early_only=False):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    world = World(device)
    base, rules, order, rep = setup(world, seeds)
    suite = Suite(world, rules[rep])
    # Exclude cold-start costs from the timers.
    train(suite, ca.select(base, rep), order[:, 0], False, cap=2)
    starts = {"base": base}
    durations = {}
    for name in ("child", "walk"):
        start = clock(device)
        w, count = ca.childhood(world, base, rules, name == "walk")
        durations[name] = clock(device) - start
        starts[name] = w
        if name == "child":
            child_traces = ca.traces(world, w, count)
            save_file({**w, "counts": count}, out / "lessons.safetensors")
        assert torch.all(count.sum(1) == ca.PRACTICE * 3 * ca.LANES)
    starts = {k: ca.select(v, rep) for k, v in starts.items()}
    cfg = {
        "seeds": seeds,
        "methods": METHODS,
        "panels": PANELS,
        "towns": TOWNS,
        "lessons": NAMES,
        "columns": COLUMNS,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
        "torch": str(torch.__version__),
        "prep_s": durations,
        "actor_bytes": ca.bytes_per_agent(base),
        "modes": ["early"] if early_only else ["early", "fixed"],
        **{
            k.lower(): getattr(ca, k)
            for k in (
                "LANES",
                "CAP",
                "EPOCHS",
                "LR",
                "ENTROPY",
                "BOUND",
                "CLIP",
                "CHECK",
                "PRACTICE",
                "NIGHT",
                "TARGET",
                "TEST",
                "VALID",
                "WIDTH",
            )
        },
    }
    print(cfg, flush=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    np.savez_compressed(
        out / "schedule.npz", order=order.cpu().numpy(), rules=rules.cpu().numpy()
    )
    for mode in cfg["modes"]:
        for method in METHODS:
            a = sequence(
                suite, order, method, starts, child_traces[rep], mode == "early"
            )
            np.savez_compressed(out / f"{mode}-{method}.npz", **a)
            print(
                mode,
                method,
                "mean",
                np.round(a["summary"].mean((0, 1))[:10], 3),
                "last",
                np.round(a["summary"][:, -1, 7:10].mean(0), 3),
                "s",
                round(a["train_seconds"] + a["sleep_seconds"], 1),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--early-only", action="store_true")
    args = parser.parse_args()
    run(args.out, args.seeds, torch.device(args.device), args.early_only)
