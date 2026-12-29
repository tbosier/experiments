"""Replay saved action distributions, keeping evaluation separate from consolidation."""

import argparse
from pathlib import Path

import torch

import child_agent as ca
import eleven
import eleven_cache as cache
from childhood import clock


def consolidate(world, state, old, new, steps, old_mass):
    """Old and new teachers contain only the observations encountered in practice."""
    assert old.size(1) == world.old_rows and new.size(1) == len(world.x)
    padded = torch.nn.functional.pad(old, (0, 0, 0, len(world.x) - world.old_rows))
    memory = old_mass * padded + (1 - old_mass) * new
    policy = ca.Sleep(state, world, memory).practice(steps)
    return policy, memory


def sleep(folder, bases, wake, device, widths, seeds, variants, steps, old_mass):
    if steps < 0 or not 0 <= old_mass <= 1:
        raise ValueError("Invalid sleep length or mixture")
    torch.set_num_threads(1)
    folder.mkdir(parents=True, exist_ok=True)
    base_index = eleven.read_index(bases)
    awake = eleven.read_index(wake)
    index = eleven.read_index(folder) if (folder / "index.json").exists() else {}
    world = eleven.Eleven(device)
    warmed = set()
    for seed in seeds:
        for width in widths:
            base = base_index[cache.key(width, seed)]
            eleven.check_base(base, width, seed)
            for variant in variants:
                ident = eleven.tag(width, seed, variant)
                day = awake[ident]
                if (
                    day["base_sha256"] != base["sha256"]
                    or day["protocol"] != eleven.PROTOCOL
                ):
                    raise ValueError(f"Mismatched teacher for {ident}")
                spec = {
                    "seed": seed,
                    "width": width,
                    "variant": variant,
                    "base_sha256": base["sha256"],
                    "wake_sha256": day["sha256"],
                    "steps": steps,
                    "old_mass": old_mass,
                    "source": day.get("source", "tune"),
                }
                if ident in index:
                    prev = index[ident]
                    if any(prev[k] != v for k, v in spec.items()):
                        raise ValueError(
                            f"Different sleep settings in {folder}. Choose a new folder."
                        )
                    cache.checked_load(folder, prev, device)
                    continue
                tick = clock(device)
                initial, old = cache.restore(bases, base, device)
                data = cache.checked_load(wake, day, device)
                state = (
                    initial
                    if spec["source"] == "local"
                    else eleven.unpack(data, "tune")
                )
                new = data["teacher"]
                load_s = clock(device) - tick
                if width not in warmed:
                    consolidate(world, state, old, new, 2, old_mass)
                    warmed.add(width)
                tick = clock(device)
                policy, memory = consolidate(world, state, old, new, steps, old_mass)
                sleep_s = clock(device) - tick
                record = {
                    **spec,
                    **cache.environment(device),
                    "load_s": load_s,
                    "sleep_s": sleep_s,
                    "weight_bytes": ca.bytes_per_agent(policy),
                    "teacher_bytes": memory.nbytes,
                    **cache.store(
                        folder / f"{ident}.safetensors",
                        {**policy, "teacher": memory},
                        device,
                    ),
                }
                restored = cache.checked_load(folder, record, device)
                restored.pop("teacher")
                record["score"] = eleven.Exam(world, seed, variant).score(restored)
                index[ident] = record
                cache.write_json(folder / "index.json", index)
        print(seed, "sleep complete", steps, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    eleven.common_args(parser)
    parser.add_argument("--wake", type=Path, default=eleven.ROOT / "wake")
    parser.add_argument("--steps", type=int, default=ca.NIGHT)
    parser.add_argument("--old-mass", type=float, default=0.5)
    args = parser.parse_args()
    sleep(
        args.folder,
        args.bases,
        args.wake,
        torch.device(args.device),
        args.widths,
        args.seeds,
        args.variants,
        args.steps,
        args.old_mass,
    )
