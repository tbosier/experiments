"""Upper-information and separate-policy comparisons for the fresh histories."""

import argparse
from pathlib import Path

import torch

from selection_replay import (
    GPU,
    STEPS,
    Record,
    clock,
    init,
    load,
    read,
    shared,
    sleep,
    slice_net,
)


def run(out):
    plan = read(out / "confirm/protocol.json")
    engine = None
    for seed in plan["seeds"]:
        sub = out / "prep" / str(seed)
        rec = Record(out / "reference" / str(seed))
        if (rec.folder / "index.json").exists():
            continue
        # Run independently, after the fixed-note students have been saved.
        assert (out / "confirm" / str(seed) / "index.json").is_file()
        full = load(sub / f"lander-{plan['landing_actions']}.safetensors")
        landing = shared(full)
        teacher = load(sub / "teacher.safetensors")
        former = slice_net(load(sub / "start.safetensors"), 0)
        rec.add(
            landing,
            {"seed": seed, "source": "separate", "history": "former", "steps": 0},
        )
        if engine is None:
            tick = clock()
            engine = sleep.Replay(former, GPU)
            setup = clock() - tick
        torch.cuda.reset_peak_memory_stats()
        tick = clock()
        data = sleep.drills(teacher, landing, None, seed, STEPS, GPU)
        target_s = clock() - tick
        tick = clock()
        engine.restart(former)
        elapsed = 0
        for k in engine.run(data):
            elapsed += clock() - tick
            rec.add(
                engine.net,
                {"seed": seed, "source": "teacher", "history": "former", "steps": k},
                elapsed,
            )
            tick = clock()
        rec.finish(
            setup_s=setup,
            target_s=target_s,
            peak_cuda=torch.cuda.max_memory_allocated(),
            batch_size=1,
            full_bytes=sum(v.nbytes for v in full.values()),
        )
        print("References", seed, round(elapsed, 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    init()
    run(args.out)
