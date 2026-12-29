"""Run an isolated gate. Each worker has its own Box2D process and engine."""

import argparse
import csv
import gzip
import hashlib
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from belief import Belief, diagnostic_filters
from sign import SIDE, SWAP, Wiring, diagnostic
from single import Single

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lander/reliability"))
from flights import NORMAL, engine, load_pilots, make
from router import GAINS, Pilot

WORLDS = (
    "reverse",
    "combined",
    "wind",
    "late",
    "restore",
    "two",
    "home",
    "weak",
    "weak_swap",
)
HEADER = [
    "world",
    "pilot",
    "arm",
    "start",
    "outcome",
    "ticks",
    "reward",
    "final_x",
    "onset",
    "clear",
    "first_cue",
    "detected",
    "correct_after_cue",
    "restored",
    "flipped",
    "early",
    "wrong_buttons",
    "swaps",
    "main",
    "side",
]
BATCH = 64


def policy(n, arm):
    if arm in ("repeat", "feasible"):
        return Single(n, arm)
    return Belief(n, arm) if arm in ("hmm", "imm") else Wiring(n, arm)


def one_batch(bank, slot, arm, world, first, n):
    start = time.perf_counter()
    envs = [
        make(
            "home"
            if world == "home"
            else "weak"
            if world.startswith("weak")
            else "wind"
        )
        for _ in range(n)
    ]
    if world.startswith("weak"):
        engine.MAIN_ENGINE_POWER = NORMAL * 0.82
    try:
        obs = np.stack([e.reset(seed=first + i)[0] for i, e in enumerate(envs)])
        # Randomness for onset is independent of simulator and decision code.
        times = np.array(
            [
                np.random.default_rng([first + i, 7941]).integers(35, 85)
                for i in range(n)
            ]
        )
        restore = world == "restore"
        reverse = world in ("reverse", "combined", "restore", "two", "weak_swap")
        lag = 2 if world == "two" else int(world in ("combined", "late", "restore"))
        ref = Pilot(bank, slot, 0, GAINS.index((16, 8, 0)), False, [])
        wiring = None if arm in ("drift", "known") else policy(n, arm)
        inputs, outputs = [], []
        rows = []
        reward = np.zeros(n)
        zeros = np.zeros(n, dtype=int)
        prev, older = zeros, zeros
        alive = list(range(n))
        live = np.ones(n, bool)
        cue, detected, after, back = (np.full(n, -1) for _ in range(4))
        ever, early = np.zeros(n, bool), np.zeros(n, bool)
        wrong, swaps, main, side = (zeros.copy() for _ in range(4))
        air = np.ones(n, bool)
        infer_s = 0.0
        for t in range(1000):
            fault = (t >= times) & ((t < times + 65) if restore else True)
            rev = fault & reverse
            clock = time.perf_counter()
            intended = ref(obs)
            if wiring is None:
                flip = rev if arm == "known" else zeros.astype(bool)
                sent = np.where(flip, SWAP[intended], intended)
            else:
                sent = wiring.decide(obs, intended)
                flip = wiring.flip
            infer_s += time.perf_counter() - clock
            if arm != "known":
                inputs.append(obs.copy())
                outputs.append(sent)
            # Simulator and evaluation have private state. No latents go to ref or wiring.
            queued = np.where(fault, prev if lag == 1 else older, sent) if lag else sent
            executed = np.where(rev, SWAP[queued], queued)
            air &= ~obs[:, 6:].any(1)
            sample = live & air
            ever |= live & flip
            early |= live & flip & (t < times)
            detected[sample & rev & flip & (detected < 0)] = t
            after[sample & rev & flip & (cue >= 0) & (after < 0)] = t
            back[
                sample
                & restore
                & (t >= times + 65)
                & ~flip
                & (detected >= 0)
                & (back < 0)
            ] = t
            # A nonzero delivered jet whose opposite cannot be explained by the other delay.
            clue = (SIDE[queued] != 0) & (SIDE[sent] + SIDE[prev] != 0)
            cue[sample & rev & clue & (cue < 0)] = t + 1
            wrong += live & (flip != rev) & (SIDE[sent] != 0)
            swaps += live & (sent != intended)
            main += live & (executed == 2)
            side += live & (SIDE[executed] != 0)
            older, prev = prev, sent
            left = []
            for j in alive:
                obs[j], r, term, trunc, _ = envs[j].step(int(executed[j]))
                reward[j] += r
                if not (term or trunc):
                    left.append(j)
                    continue
                outcome = (
                    "land"
                    if term and r == 100
                    else "impact"
                    if envs[j].unwrapped.game_over
                    else "escape"
                    if term
                    else "timeout"
                )
                live[j] = False
                rows.append(
                    (
                        world,
                        41 + slot,
                        arm,
                        first + j,
                        outcome,
                        t + 1,
                        round(float(reward[j]), 5),
                        round(float(obs[j, 0]), 6),
                        times[j] if reverse or lag else -1,
                        times[j] + 65 if restore else -1,
                        cue[j],
                        detected[j],
                        after[j],
                        back[j],
                        int(ever[j]),
                        int(early[j]),
                        wrong[j],
                        swaps[j],
                        main[j],
                        side[j],
                    )
                )
            alive = left
            if not alive:
                break
        assert len(rows) == n
        sim_s = time.perf_counter() - start
        # Independently reinitialize the controller. No schedule, terminal flags,
        # condition, environment object, rewards or future observations are provided.
        replay = time.perf_counter()
        actions = (
            verify_prefix(bank, slot, arm, inputs, outputs, rows)
            if arm != "known"
            else 0
        )
        return sorted(rows), [sim_s, infer_s, time.perf_counter() - replay, actions]
    finally:
        engine.MAIN_ENGINE_POWER = NORMAL
        for e in envs:
            e.close()


def verify_prefix(bank, slot, arm, inputs, outputs, rows):
    pilot = Pilot(bank, slot, 0, GAINS.index((16, 8, 0)), False, [])
    wire = None if arm == "drift" else policy(len(inputs[0]), arm)
    for obs, expected in zip(inputs, outputs, strict=True):
        act = pilot(obs)
        if wire is not None:
            act = wire.decide(obs, act)
        if not np.array_equal(act, expected):
            raise AssertionError("prefix reconstruction failed")
    return sum(row[5] for row in rows)


def task(args):
    root, scratch, slot, arm, world, first, count = args
    bank, _ = load_pilots(root, scratch)
    rows = []
    cost = np.zeros(4)
    for k in range(0, count, BATCH):
        data, wall = one_batch(bank, slot, arm, world, first + k, min(BATCH, count - k))
        rows.extend(data)
        cost += wall
    if scratch:
        rows = [(*r[:2], "scratch_" + r[2], *r[3:]) for r in rows]
    return rows, cost.tolist()


def schedule(stage, root, winner):
    if stage == "screen":
        designs = [(WORLDS[:2], ["drift", "known"], 64)]
        base = 172000000
    elif stage == "dev":
        designs = [(WORLDS[:5], ["drift", "known", "three", "best", "vote"], 96)]
        base = 173000000
    elif stage == "pair":
        designs = [(WORLDS[:5], [winner], 96)]
        base = 173000000
    elif stage == "fresh":
        designs = [
            (WORLDS[:2], ["three", winner], 512),
            (("home", "wind", "late"), ["three", winner], 128),
        ]
        base = 177000000
    elif stage == "filters":
        designs = [(WORLDS[:5], ["hmm", "imm"], 96)]
        base = 173000000
    elif stage == "confirm":
        designs = [
            (WORLDS[:2], [winner], 512),
            (("home", "wind", "late", "restore", "two"), [winner], 128),
        ]
        base = 175000000
    elif stage == "transfer":
        designs = [(("weak", "weak_swap"), [winner], 128)]
        base = 176000000
    elif stage == "test":
        controls = ["drift", "three", "best", "vote"]
        arms = controls[: controls.index(winner) + 1]
        designs = [
            (WORLDS[:2], arms + ["known"], 512),
            (("home", "wind", "late", "restore", "two"), ["drift", winner], 128),
        ]
        base = 175000000
    else:
        designs = [
            (("weak", "weak_swap"), ["drift", winner] if winner else ["drift"], 128)
        ]
        base = 176000000
    for worlds, arms, count in designs:
        for w in worlds:
            for slot in range(6):
                for arm in arms:
                    for scratch in (
                        [False, True] if stage in ("context", "transfer") else [False]
                    ):
                        yield (
                            root,
                            scratch,
                            slot,
                            arm,
                            w,
                            base + 10000 * WORLDS.index(w),
                            count,
                        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=[
            "screen",
            "dev",
            "test",
            "context",
            "filters",
            "confirm",
            "transfer",
            "pair",
            "fresh",
        ],
    )
    parser.add_argument(
        "--root", type=Path, default=Path("../../lander/adaptation/results")
    )
    parser.add_argument("--out", type=Path, default=Path("runs/a"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--winner",
        choices=["three", "best", "vote", "hmm", "imm", "repeat", "feasible"],
    )
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    prefix = out / args.stage
    if prefix.with_suffix(".json").exists() or prefix.with_suffix(".csv.gz").exists():
        raise FileExistsError(prefix)
    if args.stage == "test" and args.winner is None:
        parser.error("specify the qualifying controller")
    if args.stage in ("pair", "fresh") and args.winner not in ("repeat", "feasible"):
        parser.error("specify a passing first-response rule")
    if args.stage in ("confirm", "transfer") and args.winner not in ("hmm", "imm"):
        parser.error("specify the qualifying filter")
    checks = diagnostic() + "; " + diagnostic_filters()
    start = time.perf_counter()
    meta = {
        "checks": checks,
        "actors": load_pilots(args.root)[1],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "workers": args.workers,
        "stage": args.stage,
        "winner": args.winner,
        "source": {
            f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
            for f in ("bench.py", "sign.py", "belief.py", "single.py")
        },
    }
    if args.stage in ("context", "transfer"):
        meta["scratch"] = load_pilots(args.root, True)[1]
    jobs = list(schedule(args.stage, args.root, args.winner))
    costs = {}
    with (
        ProcessPoolExecutor(max_workers=args.workers) as pool,
        gzip.open(prefix.with_suffix(".csv.gz"), "wt") as f,
    ):
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HEADER)
        for i, (rows, cost) in enumerate(pool.map(task, jobs)):
            writer.writerows(rows)
            k = ".".join(map(str, rows[0][:3]))
            costs[k] = cost
            if (i + 1) % 12 == 0 or i == len(jobs) - 1:
                print(
                    i + 1,
                    len(jobs),
                    k,
                    round(time.perf_counter() - start, 1),
                    flush=True,
                )
    meta.update(wall=time.perf_counter() - start, costs=costs)
    prefix.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")


if __name__ == "__main__":
    main()
