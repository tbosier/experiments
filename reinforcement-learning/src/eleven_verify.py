"""Load saved actors and replay their held-out exams without any training."""

import argparse
from pathlib import Path

import torch

import child_agent as ca
import child_mixed as mixed
import eleven
import eleven_cache as cache
from eleven_local import Local

STAGES = ("tune16", "cue16", "cue64", "cue128", "cue256")


@torch.no_grad()
def verify(folder, device, widths, seeds):
    torch.set_num_threads(1)
    stages = ("bases", "wake", "local", *STAGES)
    index = {k: eleven.read_index(folder / k) for k in stages}
    world = eleven.Eleven(device)
    total = 0
    exams = 0
    for seed in seeds:
        for width in widths:
            entry = index["bases"][cache.key(width, seed)]
            eleven.check_base(entry, width, seed)
            initial, old = cache.restore(folder / "bases", entry, device)
            torch.testing.assert_close(old.sum(), torch.ones((), device=device))
            total += 1
            for variant in eleven.VARIANTS:
                ident = eleven.tag(width, seed, variant)
                exam = eleven.Exam(world, seed, variant)
                day = index["wake"][ident]
                before = exam.score(initial)
                assert entry["test"] == before["old"] and before == day["base"]
                exams += 1
                for stage in stages[1:]:
                    row = index[stage][ident]
                    assert row["base_sha256"] == entry["sha256"]
                    weights = cache.checked_load(folder / stage, row, device)
                    memory = weights.pop("teacher")
                    assert memory.nbytes == row["teacher_bytes"]
                    torch.testing.assert_close(
                        memory.sum(), torch.ones((), device=device)
                    )
                    if stage == "wake":
                        for name in eleven.METHODS:
                            actor = eleven.unpack(weights, name)
                            assert ca.bytes_per_agent(actor) == row["weight_bytes"]
                            assert exam.score(actor) == row[name]["score"]
                        exams += 2
                    elif stage == "local":
                        policy = Local(initial, world)
                        policy.w["cue"].copy_(weights["cue"])
                        actions = policy.policy_logits().argmax(-1)
                        assert exam.choices(actions) == row["score"]
                        assert row["score"]["old"] == before["old"]
                        exams += 1
                    else:
                        # The last exam uses the six neural tensors alone.
                        source = "wake" if stage == "tune16" else "local"
                        assert row["wake_sha256"] == index[source][ident]["sha256"]
                        assert set(weights) == set(cache.KEYS)
                        assert ca.bytes_per_agent(weights) == entry["weight_bytes"]
                        assert exam.score(weights) == row["score"]
                        exams += 1
                    total += 1
    print(f"Verified {total} files and {exams} policy evaluations on {device}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=eleven.ROOT)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--widths", type=int, nargs="+", default=cache.WIDTHS)
    p.add_argument("--seeds", type=int, nargs="+", default=mixed.SEEDS)
    args = p.parse_args()
    verify(args.folder, torch.device(args.device), args.widths, args.seeds)
