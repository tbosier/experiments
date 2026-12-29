"""Build reusable, verified ten-town actors using the published mixed PPO schedule."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

import child_agent as ca
import child_mixed as mixed
from child_world import DIM, N, Trip, World
from childhood import clock

STUDY = Path(__file__).resolve().parents[1] / "childhood"
WIDTHS = (ca.WIDTH, mixed.WIDE)
KEYS = ("w0", "b0", "w1", "b1", "w2", "b2")
RECIPE = "mixed-ten-v1"


def environment(device):
    return {
        "device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "CPU",
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "dtype": "float32",
    }


def write_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def store(path, tensors, device):
    """Commit only after every saved tensor round-trips exactly."""
    tmp = path.with_suffix(".safetensors.tmp")
    save_file({key: v.detach().contiguous() for key, v in tensors.items()}, tmp)
    restored = load_file(tmp, device=str(device))
    if set(restored) != set(tensors) or not all(
        torch.equal(restored[k], v) for k, v in tensors.items()
    ):
        raise ValueError(f"Round trip failed for {path}")
    tmp.replace(path)
    return {
        "file": path.name,
        "sha256": digest(path),
        "file_bytes": path.stat().st_size,
    }


def checked_load(folder, entry, device):
    path = folder / entry["file"]
    if path.stat().st_size != entry["file_bytes"] or digest(path) != entry["sha256"]:
        raise ValueError(f"Invalid checkpoint {path}")
    return load_file(path, device=str(device))


def saved_exams(seed, device):
    """Use the exact held-out trips even when CUDA and CPU sample differently."""
    folder = STUDY / "eleven" / "exams"
    catalog = folder / "index.json"
    if not catalog.exists():
        return None
    row = json.loads(catalog.read_text()).get(str(seed))
    if row is None:
        return None
    tensors = checked_load(folder, row, device)
    trips = {}
    for name in ("old", "standard", "reversed"):
        prefix = name + "."
        fields = {}
        for key, value in tensors.items():
            if key.startswith(prefix):
                k = key.removeprefix(prefix)
                fields[k] = value.bool() if k == "active" else value.long()
        trips[name] = Trip(**fields, distance=row["distance"])
    return trips


def key(width, seed):
    return f"{width}-{seed}"


def restore(folder, entry, device):
    width = entry["width"]
    if entry["recipe"] != RECIPE or entry["actions"] != mixed.BUDGET:
        raise ValueError("Expected the joint ten-town checkpoint")
    data = checked_load(folder, entry, device)
    targets = data.pop("teacher")
    if tuple(data["w0"].shape) != (1, DIM, width) or set(data) != set(KEYS):
        raise ValueError("Incompatible policy")
    if ca.bytes_per_agent(data) != entry["weight_bytes"] or targets.shape != (
        1,
        491,
        4,
    ):
        raise ValueError("Incompatible weights or teacher table")
    return data, targets


def rules(seed, device):
    # Match child_mixed.run, including the generator used for the original rules.
    return torch.randint(
        2, (1, 2 * N), generator=torch.Generator().manual_seed(452921 + seed)
    ).to(device)


def train(world, draws, width, seed, updates):
    dev = world.device
    initial = ca.initial([seed], dev, width)
    tick = clock(dev)
    agent = ca.Learner(initial, world)
    for index in draws.mixed[:updates]:
        agent.update(mixed.slice_trip(draws.trips, index), draws.coins[:, :, index])
    training_s = clock(dev) - tick
    return agent, training_s


def build(folder, device, widths, seeds):
    torch.set_num_threads(1)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "index.json"
    entries = json.loads(path.read_text()) if path.exists() else {}
    world = World(device)
    warmed = set()
    for seed in seeds:
        draws = None
        for width in np.random.default_rng(seed + 71853).permutation(widths).tolist():
            tag = key(width, seed)
            if tag in entries:
                restore(folder, entries[tag], device)
                print("Verified and reused", tag, flush=True)
                continue
            if draws is None:
                draws = mixed.Draws(world, rules(seed, device), seed)
                exams = saved_exams(seed, device)
                if exams is not None:
                    draws.test = exams["old"]
            if width not in warmed:
                train(world, draws, width, seed, 2)
                warmed.add(width)
            agent, seconds = train(world, draws, width, seed, mixed.MATCH)
            actions = int(agent.count.sum().item())
            assert actions == mixed.BUDGET
            tick = clock(device)
            teacher = ca.traces(world, agent.w, agent.count)
            notes_s = clock(device) - tick
            scores = mixed.evaluate(world, agent.w, draws.test, ca.TEST).tolist()
            record = {
                "recipe": RECIPE,
                "seed": seed,
                "width": width,
                **environment(device),
                "actions": actions,
                "updates": mixed.MATCH,
                "epochs": ca.EPOCHS,
                "training_s": seconds,
                "teacher_s": notes_s,
                "weight_bytes": ca.bytes_per_agent(agent.w),
                "teacher_bytes": teacher.nbytes,
                "test": scores,
            }
            archived = STUDY / "mixed" / f"{seed}.npz"
            if archived.exists() and width in WIDTHS:
                with np.load(archived) as prev:
                    before = prev["mixed_test" if width == ca.WIDTH else "wide_test"]
                record["prior_max_abs_diff"] = float(np.abs(before - scores).max())
            target = folder / (tag + ".safetensors")
            record.update(store(target, {**agent.w, "teacher": teacher}, device))
            weights, _ = restore(folder, record, device)
            assert (
                scores == mixed.evaluate(world, weights, draws.test, ca.TEST).tolist()
            )
            entries[tag] = record
            write_json(path, entries)
            print(
                tag,
                f"{seconds:.3f}s {np.mean(scores):.2%}",
                "delta",
                record.get("prior_max_abs_diff"),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--widths", nargs="+", type=int, default=WIDTHS)
    p.add_argument("--seeds", nargs="+", type=int, default=mixed.SEEDS)
    args = p.parse_args()
    build(args.folder, torch.device(args.device), args.widths, args.seeds)
