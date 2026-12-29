"""Fit independent students in a GPU batch. No access to the landing teacher."""

import argparse
from pathlib import Path

import torch

from relay_sleep import land_loss
from selection_replay import (
    BATCH,
    CHECKS,
    GPU,
    SEEDS,
    STEPS,
    Record,
    archive,
    clock,
    digest,
    dream,
    init,
    load,
    output,
    pulse_loss,
    read,
    rng,
    sleep,
    slice_net,
    stack,
    tagged,
)


class Parallel(sleep.Replay):
    def step(self):
        self.opt.zero_grad(set_to_none=True)
        z = output(self.net, self.obs)
        # Per-replica means are summed. No gradients or optimizer statistics
        # are averaged across independent policies.
        loss = (
            pulse_loss(z[:, :BATCH, 4], self.fly).mean(1)
            + land_loss(z[:, BATCH:, :4], self.land).mean(1)
        ).sum()
        loss.backward()
        self.opt.step()

    def practice(self, initial, examples, course, pulses, checks=CHECKS):
        self.restart(initial)
        self.obs[:, BATCH:] = tagged(examples[..., :8], False)
        self.land.copy_(examples[..., 8:])
        for i in range(STEPS):
            self.obs[:, :BATCH].copy_(course[i])
            self.fly.copy_(pulses[i])
            self.lr.fill_(0.002 * (1 - 0.92 * i / STEPS))
            self.graph.replay()
            if i + 1 in checks:
                yield i + 1


def plans(folder, screen, device=GPU):
    inputs = []
    rows = []
    signatures = {}
    for src in ("real", "synthetic"):
        book = folder / f"{src}.safetensors"
        data = read(folder / f"{src}.json")
        assert digest(book) == data["sha"]
        signatures[src] = data["sha"]
        notes = load(book, device)["notes"]
        for item in data["entries"]:
            draw, method = item["draw"], item["method"]
            # Exploratory extension after seeing the first four pilot pairs.
            # These are prefixes of the same pre-transfer 64-example sets.
            sizes = (16, 64) if not screen and src == "real" else data["budgets"]
            for n in sizes:
                histories = ["former"]
                if src == "real" and (
                    (method == "uniform" and n == 64)
                    or (not screen and method == "weighted")
                ):
                    histories.append("flight")
                if not screen and src == "synthetic":
                    if draw != 0 or method != "uniform" or n != 256:
                        continue
                    histories.extend(["fresh", "reset", "flight"])
                for history in histories:
                    rows.append(
                        {
                            "seed": data["seed"],
                            "history": history,
                            "source": src,
                            "method": method,
                            "draw": draw,
                            "k": n,
                        }
                    )
                    # Repeating the prefix keeps all minibatches exactly the same size.
                    inputs.append(notes[item["index"], :n].repeat(BATCH // n, 1))
    return rows, torch.stack(inputs).float(), signatures


@torch.no_grad()
def targets(teacher, seed):
    x, _ = dream(STEPS, rng(940100 + seed), GPU)
    x = tagged(x, True)
    pulses = output(teacher, x.reshape(1, -1, 9))[..., 4].view(STEPS, BATCH)
    return x, pulses


def fit(folder, seed, starts, teacher, engine, screen):
    if (folder / "index.json").exists():
        return engine
    torch.cuda.reset_peak_memory_stats()
    rows, examples, hashes = plans(folder, screen)
    assert all(r["seed"] == seed for r in rows)
    initial = stack([starts[r["history"]] for r in rows])
    tick = clock()
    if engine is None:
        engine = Parallel(initial, GPU)
        engine.setup_s = clock() - tick
    assert engine.obs.shape[0] == len(rows)
    rec = Record(folder)
    for history, net in starts.items():
        rec.add(net, {"seed": seed, "source": "start", "history": history, "steps": 0})
    tick = clock()
    x, f = targets(teacher, seed)
    target_s = clock() - tick
    tick = clock()
    elapsed = 0
    for k in engine.practice(initial, examples, x, f):
        elapsed += clock() - tick
        for i, desc in enumerate(rows):
            rec.add(slice_net(engine.net, i), dict(**desc, steps=k), elapsed)
        tick = clock()
    rec.finish(
        target_s=target_s,
        setup_s=engine.setup_s,
        notes_sha=hashes,
        peak_cuda=torch.cuda.max_memory_allocated(),
        batch_size=len(rows),
    )
    print(
        "Rehearsed",
        seed,
        len(rows),
        "policies",
        round(elapsed, 3),
        "seconds in parallel",
        flush=True,
    )
    return engine


def run(out, split):
    engine = None
    screen = split == "screen"
    if screen:
        naive = load(out / "archived" / "flight-only.safetensors")
        seeds = SEEDS
    else:
        seeds = read(out / "confirm" / "protocol.json")["seeds"]
    for i, seed in enumerate(seeds):
        folder = out / split / str(seed)
        if screen:
            teacher = archive(seed, "new_only")
            starts = {"former": teacher, "flight": slice_net(naive, i)}
        else:
            directory = out / "prep" / str(seed)
            states = load(directory / "start.safetensors")
            starts = {
                name: slice_net(states, i)
                for i, name in enumerate(read(directory / "transfer.json")["histories"])
            }
            teacher = load(directory / "teacher.safetensors")
        engine = fit(folder, seed, starts, teacher, engine, screen)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("split", choices=("screen", "confirm"))
    args = p.parse_args()
    init()
    run(args.out, args.split)
