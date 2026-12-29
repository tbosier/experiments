"""Regenerate missing spin traces and check the first possible sign assignment."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from gates import groups
from single import decide

WORLDS = ("reverse", "combined", "wind", "late")


def recreate(job):
    from bench import BATCH, GAINS, SWAP, Pilot, load_pilots, make

    root, slot, world, rows = job
    bank, _ = load_pilots(root)
    records = []
    envs = [make("wind") for _ in range(BATCH)]
    try:
        for k in range(0, len(rows), BATCH):
            sub = rows[k : k + BATCH]
            obs = np.stack(
                [envs[i].reset(seed=r["start"])[0] for i, r in enumerate(sub)]
            )
            ref = Pilot(bank, slot, 0, GAINS.index((16, 8, 0)), False, [])
            prev = np.zeros(len(sub), int)
            reward = np.zeros(len(sub))
            alive = list(range(len(sub)))
            log = [[] for _ in sub]
            air = np.ones(len(sub), bool)
            for t in range(1000):
                issued = ref(obs)
                left = []
                for i in alive:
                    row = sub[i]
                    active = 0 <= row["onset"] <= t
                    delivered = (
                        prev[i]
                        if active and world in ("late", "combined")
                        else issued[i]
                    )
                    action = (
                        SWAP[delivered]
                        if active and world in ("reverse", "combined")
                        else delivered
                    )
                    w = obs[i, 5]
                    air[i] &= not obs[i, 6:].any()
                    env = envs[i]
                    obs[i], r, term, trunc, _ = env.step(int(action))
                    reward[i] += r
                    if not term and not trunc:
                        left.append(i)
                        if air[i] and not obs[i, 6:].any():
                            log[i].append((issued[i], obs[i, 5] - w))
                        continue
                    result = (
                        "land"
                        if term and r == 100
                        else "impact"
                        if env.unwrapped.game_over
                        else "escape"
                        if term
                        else "timeout"
                    )
                    assert row["outcome"] == result and t + 1 == row["ticks"]
                    assert round(float(reward[i]), 5) == float(row["reward"])
                    assert round(float(obs[i, 0]), 6) == float(row["final_x"])
                prev = issued
                alive = left
                if not alive:
                    break
            assert not alive
            records.extend(log)
    finally:
        for e in envs:
            e.close()
    return records


def tasks(root, actors):
    dev = groups(root, "dev")
    test = groups(root, "test")
    for w in WORLDS:
        data = dev if w in ("reverse", "combined") else test
        for s in range(6):
            rows = [r for r in data[w, "drift"] if r["pilot"] == 41 + s]
            yield actors, s, w, rows


def collect(args):
    begin = time.perf_counter()
    logs = []
    jobs = list(tasks(args.out, args.root))
    with ProcessPoolExecutor(4) as pool:
        for batch in pool.map(recreate, jobs):
            logs.extend(batch)
    length = np.array(list(map(len, logs)), np.int16)
    cmd, y = np.asarray([pair for row in logs for pair in row]).T
    np.savez_compressed(
        args.out / "trace.npz",
        length=length,
        issued=cmd.astype(np.uint8),
        change=y.astype(np.float32),
    )
    return time.perf_counter() - begin


def check(root):
    rows = [r for *_, batch in tasks(root, None) for r in batch]
    with np.load(root / "trace.npz", allow_pickle=False) as raw:
        length, cmd, y = raw["length"], raw["issued"], raw["change"]
    assert len(length) == len(rows) and length.sum() == len(cmd) == len(y)
    assert np.isfinite(y).all() and (cmd <= 3).all()
    assert np.all(length > 0) and np.all(length < np.array([r["ticks"] for r in rows]))
    start = np.cumsum(length) - length
    prev = np.roll(cmd, 1)
    prev[start] = 0
    onset = np.array([r["onset"] for r in rows])
    world = np.array([r["world"] for r in rows])
    result = {
        "episodes": len(rows),
        "actions": sum(r["ticks"] for r in rows),
        "increments": len(y),
        "pick": None,
    }
    for rule in ("repeat", "feasible"):
        commit, neg = decide(rule, y, cmd, prev)
        arrivals = np.where(commit & neg, np.arange(1, len(cmd) + 1), np.inf)
        first = np.minimum.reduceat(arrivals, start) - start
        rec = {}
        passed = True
        for w in WORLDS:
            mask = world == w
            v, at = first[mask], onset[mask]
            n = int(np.isfinite(v).sum())
            if w in ("wind", "late"):
                passed &= n <= 7
                rec[w] = {"n": len(v), "false": n}
            else:
                early = int((v < at).sum())
                median = float(np.median(v - at))
                passed &= early == 0 and median <= 24
                rec[w] = {
                    "n": len(v),
                    "early": early,
                    "miss": len(v) - n,
                    "median": median if np.isfinite(median) else None,
                }
        result[rule] = {**rec, "pass": passed}
        if passed and result["pick"] is None:
            result["pick"] = rule
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs/a"))
    p.add_argument("--root", type=Path, default=Path("../../lander/adaptation/results"))
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    path = args.out / "trace.json"
    if args.audit:
        saved = json.loads(path.read_text())
        saved.pop("seconds")
        assert saved == check(args.out)
        print("Verified first-response screen")
    else:
        if path.exists():
            raise FileExistsError(path)
        seconds = collect(args)
        data = check(args.out)
        data["seconds"] = seconds
        path.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
        print(data)
