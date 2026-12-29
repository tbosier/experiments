"""Adapt saved policies to an eleventh town, with no practice in the first ten."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import child_agent as ca
import child_mixed as mixed
import eleven_cache as cache
from child_world import FERRY, LOGIC, N, World, simulate
from childhood import clock

ROOT = cache.STUDY / "eleven"
VARIANTS = ("standard", "reversed")
METHODS = ("scratch", "tune")
PROTOCOL = "eleven-v1"


class Eleven(World):
    """Extend the observation table without changing the policy input width."""

    def __init__(self, device):
        super().__init__(device)
        self.old_rows = len(self.x)
        self.pier = self.old_rows
        self.permit = self.pier + 2
        # Two town/tide cues and a sign that marks a reversed permit.
        start = self.start[LOGIC]
        new = torch.cat((self.x[-2:], self.x[start : start + 8])).clone()
        new[:2, 23:] = 0
        new[0, 43] = new[1, 44] = 1
        new[2:, 45] = 1
        self.x = torch.cat((self.x, new))
        self.mask = torch.cat((self.mask, self.mask[-1:].expand(10, -1)))
        self.kinds = torch.cat(
            (self.kinds, self.kinds[-2:], self.kinds[start : start + 8])
        )

    def town(self, local, variant, batch, gen, split=0):
        if variant not in VARIANTS:
            raise ValueError(variant)
        # The existing all-panels trip has a walk and all five challenges.
        # Supply only dummy labels for the unused ferry before replacing it.
        task = torch.full((1,), N + 6, device=self.device)
        dummy = torch.zeros(1, 2 * N, device=self.device, dtype=torch.long)
        trip = self.draw(task, dummy, batch, gen, split)
        tide = (trip.scene[:, :, FERRY] - self.start[FERRY]) % 2
        trip.active[:, :, FERRY] = True
        trip.scene[:, :, FERRY] = self.pier + tide
        trip.expected[:, :, FERRY] = local[tide]
        if variant == "reversed":
            trip.scene[:, :, LOGIC] += self.permit - self.start[LOGIC]
            trip.expected[:, :, LOGIC] ^= 1
        return trip


def local_rule(seed, device):
    # An independent, balanced assignment of all four possible two-tide rules.
    block, pos = divmod(seed - 1, 4)
    code = int(np.random.default_rng(895123 + block).permutation(4)[pos])
    return torch.tensor([code // 2, code % 2], device=device)


class Practice:
    def __init__(self, world, seed, variant, cap):
        local = local_rule(seed, world.device)
        g = world.generator(995311 + seed)
        batch = ca.LANES * cap
        self.trips = world.town(local, variant, batch, g)
        self.coins = torch.rand(10, 1, batch, generator=g, device=world.device)
        self.val = world.town(
            local, variant, ca.VALID, world.generator(115631 + seed), 1
        )
        self.action_count = self.trips.actions().item() // cap
        self.check_count = self.val.actions().item()

    def update(self, learner, step):
        part = slice(step * ca.LANES, (step + 1) * ca.LANES)
        learner.update(mixed.slice_trip(self.trips, part), self.coins[:, :, part])


class Exam:
    """Only for scoring already selected weights. Never passed to either learner."""

    def __init__(self, world, seed, variant, *, archived=True):
        self.world = world
        dev = world.device
        cases = cache.saved_exams(seed, dev) if archived else None
        if cases is not None:
            self.old = cases["old"]
            self.new = cases[variant]
            return
        self.old = world.draw(
            torch.arange(N, device=dev),
            cache.rules(seed, dev).expand(N, -1),
            ca.TEST,
            world.generator(332432 + seed),
            2,
        )
        self.new = world.town(
            local_rule(seed, dev), variant, ca.TEST, world.generator(370017 + seed), 2
        )

    @torch.no_grad()
    def score(self, weights):
        return self.choices(ca.logits(weights, self.world).argmax(-1))

    def choices(self, a):
        old = simulate(self.world, self.old, a.expand(N, -1))[0]
        new = simulate(self.world, self.new, a)[0]

        def station(k):
            predicted = a.gather(1, self.new.scene[:, :, k])
            return (predicted == self.new.expected[:, :, k]).float().mean().item()

        return {
            "old": old.tolist(),
            "new": new.item(),
            "ferry": station(FERRY),
            "permit": station(LOGIC),
        }


def practice(world, initial, data, cap, learner_class=ca.Learner):
    """Charge at least one update. Count every check and charge misses at the cap."""
    dev = world.device
    tick = clock(dev)
    learner = learner_class(initial, world)
    train_s = check_s = 0.0
    curve = []
    for i in range(cap):
        if i:
            tick = clock(dev)
        data.update(learner, i)
        train_s += clock(dev) - tick
        tick = clock(dev)
        with torch.no_grad():
            choices = learner.policy_logits().argmax(-1)
            score = simulate(world, data.val, choices)[0].item()
        check_s += clock(dev) - tick
        curve.append([train_s, check_s, score])
        if score >= ca.TARGET:
            break
    steps = len(curve)
    return learner, {
        "updates": steps,
        "actions": steps * data.action_count,
        "validation_actions": steps * data.check_count,
        "training_s": train_s,
        "validation_s": check_s,
        "passed": score >= ca.TARGET,
        "curve": curve,
    }


def pack(method, weights):
    return {f"{method}.{k}": weights[k] for k in cache.KEYS}


def unpack(data, method):
    return {k: data[f"{method}.{k}"] for k in cache.KEYS}


def tag(width, seed, variant):
    return f"{cache.key(width, seed)}-{variant}"


def read_index(folder):
    return json.loads((folder / "index.json").read_text())


def check_base(entry, width, seed):
    if (entry["width"], entry["seed"]) != (width, seed):
        raise ValueError("Base has a different width or seed")


def train(folder, bases, device, widths, seeds, variants, cap):
    if cap <= 0:
        raise ValueError("Need a positive update limit")
    torch.set_num_threads(1)
    folder.mkdir(parents=True, exist_ok=True)
    base_index = read_index(bases)
    index = read_index(folder) if (folder / "index.json").exists() else {}
    world = Eleven(device)
    warmed = set()
    for seed in seeds:
        rng = np.random.default_rng(71975 + seed)
        for variant in rng.permutation(variants).tolist():
            data = Practice(world, seed, variant, cap)
            for width in rng.permutation(widths).tolist():
                ident = tag(width, seed, variant)
                entry = base_index[cache.key(width, seed)]
                check_base(entry, width, seed)
                spec = {
                    "protocol": PROTOCOL,
                    "seed": seed,
                    "width": width,
                    "variant": variant,
                    "base_sha256": entry["sha256"],
                    "weight_bytes": entry["weight_bytes"],
                    "cap": cap,
                    "target": ca.TARGET,
                    "lanes": ca.LANES,
                    "epochs": ca.EPOCHS,
                    "lr": ca.LR,
                    "valid": ca.VALID,
                    "test": ca.TEST,
                }
                if ident in index:
                    prev = index[ident]
                    if any(prev[k] != v for k, v in spec.items()):
                        raise ValueError(
                            f"Different experiment in {folder}. Choose a new folder."
                        )
                    cache.checked_load(folder, prev, device)
                    print("Verified and reused", ident, flush=True)
                    continue
                tick = clock(device)
                base, _ = cache.restore(bases, entry, device)
                record = {
                    **spec,
                    **cache.environment(device),
                    "base_load_s": clock(device) - tick,
                }
                starts = {"scratch": ca.initial([seed], device, width), "tune": base}
                if width not in warmed:
                    practice(world, base, data, 2)
                    warmed.add(width)
                tensors = {}
                for m in rng.permutation(METHODS).tolist():
                    agent, record[m] = practice(world, starts[m], data, cap)
                    tensors.update(pack(m, agent.w))
                    if m == "tune":
                        tick = clock(device)
                        tensors["teacher"] = ca.traces(world, agent.w, agent.count)
                        record["teacher_s"] = clock(device) - tick
                        record["teacher_bytes"] = tensors["teacher"].nbytes
                # Only now construct the old-town test environments.
                exam = Exam(world, seed, variant)
                record["base"] = exam.score(base)
                record["scratch_start"] = exam.score(starts["scratch"])["new"]
                record.update(
                    cache.store(folder / f"{ident}.safetensors", tensors, device)
                )
                saved = cache.checked_load(folder, record, device)
                for m in METHODS:
                    record[m]["score"] = exam.score(unpack(saved, m))
                index[ident] = record
                cache.write_json(folder / "index.json", index)
                print(
                    ident,
                    "steps",
                    [record[m]["updates"] for m in METHODS],
                    "tuned new/old",
                    round(record["tune"]["score"]["new"], 3),
                    round(float(np.mean(record["tune"]["score"]["old"])), 3),
                    flush=True,
                )


def common_args(p):
    p.add_argument("folder", type=Path)
    p.add_argument("--bases", type=Path, default=ROOT / "bases")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--widths", nargs="+", type=int, default=cache.WIDTHS)
    p.add_argument("--seeds", nargs="+", type=int, default=mixed.SEEDS)
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    common_args(parser)
    parser.add_argument("--cap", type=int, default=ca.CAP)
    args = parser.parse_args()
    train(
        args.folder,
        args.bases,
        torch.device(args.device),
        args.widths,
        args.seeds,
        args.variants,
        args.cap,
    )
