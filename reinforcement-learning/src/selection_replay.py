"""Teach different students the same saved examples, using the same flight targets."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

import lander_return as back
import relay_sleep as distill
import return_sleep as sleep
from relay_fuse import forward
from relay_sleep import BATCH, STEPS, dream, output, pulse_loss, tagged
from return_flight import stack

ROOT = back.ROOT
OLD = ROOT / "lander/return"
PUBLISHED = ROOT / "lander/selection"
CHECKS = (64, 512, STEPS)
HISTORIES = ("former", "fresh", "reset", "flight")
SEEDS = back.SEEDS
GPU = torch.device("cuda")


def init():
    back.ll.configure()
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment needs CUDA")
    torch.set_float32_matmul_precision("highest")
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clock():
    return back.clock(GPU)


def rng(seed):
    return torch.Generator(device=GPU).manual_seed(seed)


def load(path, device=GPU):
    return load_file(path, device=str(device))


def save(path, net):
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().contiguous().clone() for k, v in net.items()}, path)
    check = load(path)
    assert all(torch.equal(check[k], v) for k, v in net.items())
    return digest(path)


def slice_net(net, i):
    return {k: v[i : i + 1].contiguous().clone() for k, v in net.items()}


def shared(state):
    return distill.expand(
        {
            f"{key}{i}": state[f"{2 * i}.{name}"].T[None].contiguous()
            if key == "w"
            else state[f"{2 * i}.{name}"][None, None].clone()
            for i in range(3)
            for key, name in (("w", "weight"), ("b", "bias"))
        }
    )


def reset_head(net, random):
    result = {k: v.clone() for k, v in net.items()}
    for key in ("w2", "b2"):
        result[key][..., :4] = random[key][..., :4]
    return result


def archive(seed, mode):
    return load(OLD / f"{mode}-{seed}" / "actor-0.safetensors")


def init_archived(out, source):
    """Use the six actual PPO flight teachers and the original synthetic input stream."""
    path = out / "flight-only.safetensors"
    if path.exists() and (out / "flight-only.json").exists():
        return load(path)
    raw = load(source)
    if raw["w0"].shape[0] != len(SEEDS):
        original = read(ROOT / "relay/precision/run.json")
        count = len(original["seeds"])
        first = count * original["arms"].index("111")
        assert raw["w0"].shape[0] == count * len(original["arms"])
        raw = {k: v[first : first + len(SEEDS)] for k, v in raw.items()}
    parent = save(out / "teachers.safetensors", raw)
    student = distill.trainable(stack([shared(archive(s, "scratch")) for s in SEEDS]))
    opt = torch.optim.Adam(student.values(), lr=0.002, fused=True)
    gen = rng(627041)
    tick = clock()
    for i in range(STEPS):
        # The archived batch contained twelve trials. Keep its exact RNG shape.
        x, _ = dream(12, gen, GPU)
        x = x[: len(SEEDS)]
        answer = forward(raw, x)
        logits = output(student, tagged(x, True))[..., 4]
        loss = pulse_loss(logits, answer).mean(1).sum()
        opt.param_groups[0]["lr"] = 0.002 * (1 - 0.92 * i / STEPS)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    elapsed = clock() - tick
    sha = save(path, student)
    back.write(
        out / "flight-only.json",
        {
            "teacher_sha": parent,
            "seeds": SEEDS,
            "seconds": elapsed,
            "steps": STEPS,
            "sha": sha,
        },
    )
    return load(path)


class FlightOnly(sleep.Replay):
    def step(self):
        self.opt.zero_grad(set_to_none=True)
        z = output(self.net, self.obs[:, :BATCH])[..., 4]
        loss = pulse_loss(z, self.fly).mean()
        loss.backward()
        self.opt.step()


class Record:
    """Keep one copy of step zero per student and store per-arm timing."""

    def __init__(self, folder):
        self.folder = folder
        self.models = []
        self.rows = []

    def add(self, net, desc, elapsed=0.0):
        self.rows.append(dict(**desc, index=len(self.models), seconds=elapsed))
        self.models.append({k: v.detach().clone() for k, v in net.items()})

    def finish(self, **meta):
        path = self.folder / "actors.safetensors"
        weights = stack(self.models)
        assert sum(v.nbytes for v in weights.values()) == 20500 * len(self.rows)
        sha = save(path, weights)
        back.write(
            self.folder / "index.json",
            dict(
                **meta,
                actors_sha=sha,
                actor_bytes=20500,
                device=torch.cuda.get_device_name(),
                torch=str(torch.__version__),
                rows=self.rows,
            ),
        )


def archived(out, source):
    out.mkdir(parents=True, exist_ok=True)
    template = archive(41, "new_only")
    tick = clock()
    learner = sleep.Replay(template, GPU)
    blank = FlightOnly(template, GPU)
    setup = clock() - tick
    naive = init_archived(out, source)
    for i, seed in enumerate(SEEDS):
        folder = out / str(seed)
        if (folder / "index.json").exists():
            continue
        torch.cuda.reset_peak_memory_stats()
        path = OLD / f"notes-{seed}" / "notes.safetensors"
        notes = load(path)
        assert sum(t.nbytes for t in notes.values()) == 6144
        former = archive(seed, "new_only")
        fresh = shared(archive(seed, "scratch"))
        starts = {
            "former": former,
            "reset": reset_head(former, fresh),
            "fresh": fresh,
            "flight": slice_net(naive, i),
        }
        rec = Record(folder)
        for name, net in starts.items():
            rec.add(net, {"seed": seed, "history": name, "source": "start", "steps": 0})
        tick = clock()
        x, f, y = sleep.drills(former, None, notes, seed, STEPS, GPU)
        # A cyclic permutation breaks every pairing, keeping both marginals.
        wrong = y.roll(127, 1)
        inputs_s = clock() - tick
        replicated = True
        for name, mode in [(h, "exact") for h in HISTORIES] + [
            (h, c) for h in ("former", "fresh") for c in ("shuffled", "none")
        ]:
            runner = blank if mode == "none" else learner
            data = (x, f, wrong if mode == "shuffled" else y)
            tick = clock()
            runner.restart(starts[name])
            elapsed = 0.0
            for k in runner.run(data, checks=CHECKS):
                elapsed += clock() - tick
                rec.add(
                    runner.net,
                    {"seed": seed, "history": name, "source": mode, "steps": k},
                    elapsed,
                )
                if name == "former" and mode == "exact" and k in sleep.CHECKS:
                    target = load(path.with_name(f"sleep-{k}.safetensors"))
                    replicated &= all(
                        torch.equal(v, target[key]) for key, v in runner.net.items()
                    )
                tick = clock()
        rec.finish(
            inputs_s=inputs_s,
            setup_s=setup,
            notes_sha=digest(path),
            flight_sha=digest(out / "flight-only.safetensors"),
            peak_cuda=torch.cuda.max_memory_allocated(),
            replicated=replicated,
        )
        print(
            "Identical notes",
            seed,
            len(rec.models),
            "checkpoints. Both original weights reproduced exactly?",
            replicated,
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--teachers", type=Path, default=PUBLISHED / "archived/teachers.safetensors"
    )
    args = p.parse_args()
    init()
    archived(args.out / "archived", args.teachers)
