"""Export the original CUDA test trips so CPU and CUDA can score identical inputs."""

import argparse
from pathlib import Path

import torch

import child_mixed
import eleven
import eleven_cache as cache


def export(folder, device):
    torch.set_num_threads(1)
    folder.mkdir(parents=True, exist_ok=False)
    world = eleven.Eleven(device)
    index = {}
    for seed in child_mixed.SEEDS:
        a = eleven.Exam(world, seed, "standard", archived=False)
        b = eleven.Exam(world, seed, "reversed", archived=False)
        tensors = {}
        for name, trip in (("old", a.old), ("standard", a.new), ("reversed", b.new)):
            assert trip.distance == a.old.distance
            for key, value in vars(trip).items():
                if torch.is_tensor(value):
                    short = value.to(torch.int16 if key == "scene" else torch.int8)
                    assert torch.equal(short.to(value.dtype), value)
                    tensors[f"{name}.{key}"] = short
        index[seed] = {
            "distance": a.old.distance,
            **cache.store(folder / f"{seed}.safetensors", tensors, device),
        }
    cache.write_json(folder / "index.json", index)
    print("Saved held-out inputs for", len(index), "seeds")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    export(args.folder, torch.device(args.device))
