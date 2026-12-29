"""Score previously learned worlds again, on the same independent starts."""

import argparse
from pathlib import Path

import design as d
import torch
from inflight import pilot
from practice import FOLDER
from worlds import SEEDS, TASKS, Exams, clock

import lander_ppo as ll
from sequence import SEQUENCE, home, parent

ARMS = (*SEQUENCE, "mixed")


def run(root, seeds):
    ll.configure()
    assert torch.cuda.is_available()
    exams = Exams()
    for seed in seeds:
        base = root / str(seed)
        path = base / "retention.json"
        if path.exists():
            continue
        data = {}
        # Reuse only identical policy and episode combinations from earlier scoring.
        known = {}
        for task in TASKS[1:-1]:
            for result in (base / task).glob("*/result.json"):
                r = d.read(result)
                if "hashes" not in r:
                    continue
                for n in ("0", "8"):
                    known[task, r["hashes"][f"actor-{n}.safetensors"]] = r["tests"][n]

        def score(file, targets, known=known):
            model = pilot(file)
            key = d.sha(file)
            values = {}
            t = clock()
            for task in targets:
                if (task, key) not in known:
                    known[task, key] = exams.score(model, task, "test", 32).tolist()
                values[task] = known[task, key]
            return {"scores": values, "hash": key, "seconds": clock() - t}

        for kind in (False, True):
            data["home_effect" if kind else "home"] = score(home(seed, kind), ["home"])
        for arm in ARMS:
            prior = parent(root, seed, arm, 3)
            after = base / "weak" / arm / "actor-8.safetensors"
            data[arm] = {
                "before": score(prior, TASKS[:-1]),
                "after": score(after, TASKS[:-1]),
            }
        d.write(path, data)
        print("Retested", seed, flush=True)
    exams.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    cli.add_argument("--root", type=Path, default=FOLDER)
    args = cli.parse_args()
    run(args.root, args.seeds)
