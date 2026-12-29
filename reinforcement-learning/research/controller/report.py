"""Rebuild the public tables, holding each initial start together across pilots."""

import argparse
import csv
import hashlib
import json
import statistics as stats
from collections import Counter
from pathlib import Path

import numpy as np
from gates import (
    groups,
    lag,
    landing,
    pct,
    qualifies,
    screen,
    select,
    select_filter,
)

PILOTS = tuple(range(41, 47))
FAULTS = ("reverse", "combined")
BASE = Path(__file__).resolve().parent
ACTORS = BASE / "../../lander/adaptation/results"


def load(path):
    return json.loads(path.read_text())


def save(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def actor_ids(actors):
    seq, scratch = [], []
    for pilot in PILOTS:
        p = actors / str(pilot)
        seq.append(digest(p / "both/series/actor-8.safetensors"))
        folder = p / "weak/scratch"
        d = load(folder / "result.json")
        k = d["selected"] if d["selected"] is not None else d["limit"]
        scratch.append(digest(folder / f"actor-{k}.safetensors"))
    return seq, scratch


def audit(root, stage, ids):
    from gates import allow, schedule

    meta = load(root / f"{stage}.json")
    allow(root, stage, meta["winner"])
    assert meta["stage"] == stage and meta["actors"] == ids[0]
    if "scratch" in meta:
        assert meta["scratch"] == ids[1]
    cells = groups(root, stage)
    assert len(meta["costs"]) == len(cells) * 6
    n = 0
    for _, scratch, slot, arm, world, start, count in schedule(
        stage, ACTORS, meta["winner"]
    ):
        if scratch:
            arm = "scratch_" + arm
        pilot = 41 + slot
        rows = [r for r in cells[world, arm] if r["pilot"] == pilot]
        assert [x["start"] for x in rows] == list(range(start, start + count))
        sim, infer, replay, actions = meta["costs"][f"{world}.{pilot}.{arm}"]
        assert sim >= infer > 0 and replay >= 0
        assert actions == (0 if arm == "known" else sum(r["ticks"] for r in rows))
        n += len(rows)
        for r in rows:
            assert 1 <= r["ticks"] <= 1000
            assert r["outcome"] in ("land", "impact", "timeout", "escape")
            assert r["outcome"] != "timeout" or r["ticks"] == 1000
            assert 0 <= r["main"] + r["side"] <= r["ticks"]
            assert r["flipped"] in (0, 1) and r["early"] <= r["flipped"]
            assert (
                r["onset"] == -1
                if world in ("home", "weak", "wind")
                else 35 <= r["onset"] < 85
            )
            assert r["clear"] == (r["onset"] + 65 if world == "restore" else -1)
            if arm.endswith("drift"):
                assert r["flipped"] == 0 and r["swaps"] == 0
            if arm == "known":
                assert r["wrong_buttons"] == 0
            if r["detected"] >= 0:
                assert r["onset"] <= r["detected"] < r["ticks"] and r["flipped"]
            if r["correct_after_cue"] >= 0:
                assert 0 <= r["first_cue"] <= r["correct_after_cue"] < r["ticks"]
    assert n == sum(map(len, cells.values()))
    return cells, meta


def metric(r, end, start):
    values = [lag(x, end, start) for x in r]
    return stats.median(values) if any(np.isfinite(values)) else ""


def row(stage, w, a, r, cost, pilot="all"):
    counts = Counter(x["outcome"] for x in r)
    ticks = sum(x["ticks"] for x in r)
    sim, infer, replay, checked = cost
    return {
        "stage": stage,
        "world": w,
        "arm": a,
        "pilot": pilot,
        "episodes": len(r),
        "landing_pct": f"{landing(r):.4f}",
        **{k: counts[k] for k in ("land", "impact", "escape", "timeout")},
        "flips": sum(v["flipped"] for v in r),
        "flips_pct": f"{pct(r, 'flipped'):.4f}",
        "early_flips": sum(v["early"] for v in r),
        "detected": sum(v["detected"] >= 0 for v in r),
        "by_24": sum(lag(v, "detected", "onset") <= 24 for v in r),
        "back": sum(v["restored"] >= 0 for v in r),
        "median_ticks": metric(r, "detected", "onset"),
        "median_to_cue": metric(r, "first_cue", "onset"),
        "median_after_cue": metric(r, "correct_after_cue", "first_cue"),
        "median_return": metric(r, "restored", "clear"),
        **{k: sum(v[k] for v in r) for k in ("swaps", "wrong_buttons", "side", "main")},
        "actions": ticks,
        "mean_reward": f"{stats.mean(float(x['reward']) for x in r):.3f}",
        "simulation_worker_s": f"{sim:.5f}",
        "policy_worker_s": f"{infer:.5f}",
        "batch_us_per_live_tick": f"{1e6 * infer / ticks:.3f}",
        "replay_worker_s": f"{replay:.5f}",
        "checked_commands": int(checked),
    }


def paired(tag, cells, worlds, a, b):
    # Draw whole starts independently within each world. A start is one
    # observation across six fixed pilots. No resampling of pilot weights.
    rng = np.random.default_rng(573015)
    diffs = []
    draws = np.zeros(10000)
    saved = spoiled = 0
    for w in worlds:
        x, y = cells[w, a], cells[w, b]
        for key in ("pilot", "start", "onset", "clear"):
            assert [r[key] for r in x] == [r[key] for r in y]
        d = np.array(
            [
                int(r["outcome"] == "land") - int(q["outcome"] == "land")
                for r, q in zip(x, y, strict=True)
            ]
        ).reshape(6, -1)
        saved += int((d == 1).sum())
        spoiled += int((d == -1).sum())
        diffs.append(d.mean(1))
        v = d.mean(0)
        for j in range(0, len(draws), 500):
            draws[j : j + 500] += v[rng.integers(len(v), size=(500, len(v)))].mean(1)
    low, high = np.quantile(draws * 100 / len(worlds), [0.025, 0.975])
    gains = np.mean(diffs, 0) * 100
    return {
        "stage": tag,
        "worlds": "+".join(worlds),
        "arm": a,
        "against": b,
        "pairs": sum(len(cells[w, a]) for w in worlds),
        "saved": saved,
        "spoiled": spoiled,
        "gain_pp": f"{gains.mean():.4f}",
        "lower": f"{low:.4f}",
        "upper": f"{high:.4f}",
        "pilots_better": int((gains > 0).sum()),
        **{str(p): f"{z:.4f}" for p, z in zip(PILOTS, gains, strict=True)},
    }


def costs(stage, meta, cells):
    rows = [x for r in cells.values() for x in r]
    return {
        "stage": stage,
        "episodes": len(rows),
        "actions": sum(x["ticks"] for x in rows),
        "wall_s": f"{meta['wall']:.4f}",
        "replayed_decisions": int(sum(c[3] for c in meta["costs"].values())),
    }


def report(root, out, actors):
    from trace import check

    from belief import diagnostic_filters
    from gates import select_pair
    from sign import diagnostic

    diagnostic()
    diagnostic_filters()
    out.mkdir(exist_ok=True, parents=True)
    ids = actor_ids(actors)
    totals, pilots, bill, comparisons = [], [], [], []
    sets = {}
    for stage in ("screen", "dev", "filters", "test", "context", "pair"):
        cells, meta = audit(root / "a", stage, ids)
        sets[stage] = cells
        bill.append(costs(stage, meta, cells))
        for (w, a), r in cells.items():
            time = np.zeros(4)
            for p in PILOTS:
                v = meta["costs"][f"{w}.{p}.{a}"]
                time += v
                pilots.append(row(stage, w, a, [x for x in r if x["pilot"] == p], v, p))
            totals.append(row(stage, w, a, r, time))
    dev = sets["dev"] | sets["filters"] | sets["pair"]
    test, ctx = sets["test"], sets["context"]
    tr = load(root / "a/trace.json")
    trace_seconds = tr.pop("seconds")
    assert check(root / "a") == tr and tr["pick"] == "repeat"
    assert screen(sets["screen"]) and select(dev) == "three"
    assert select_filter(dev) is None and not select_pair(dev, "repeat")
    bill.append(
        {
            "stage": "trace",
            "episodes": tr["episodes"],
            "actions": tr["actions"],
            "wall_s": f"{trace_seconds:.4f}",
            "replayed_decisions": "",
        }
    )
    critic = load(root / "b/report.json")
    run = load(root / "b/run.json")
    assert run["actors"] == ids[0] and not critic["advance"]
    bill.append(
        {
            "stage": "rescue",
            "episodes": run["episodes"],
            "actions": run["actions"],
            "wall_s": f"{run['seconds'] + critic['fit_seconds']:.4f}",
            "replayed_decisions": run["verified_commands"],
        }
    )
    primary = paired("test", test, FAULTS, "three", "drift")
    comparisons.append(primary)
    for w in ("reverse", "combined", "home", "wind", "late", "restore", "two"):
        comparisons.append(paired("test", test, [w], "three", "drift"))
    comparisons.append(paired("test", test, FAULTS, "known", "three"))
    for w in ("weak", "weak_swap"):
        for a, b in (
            ("three", "scratch_three"),
            ("three", "drift"),
            ("scratch_three", "scratch_drift"),
        ):
            comparisons.append(paired("context", ctx, [w], a, b))
    assert (
        qualifies(test, "three")
        and float(primary["gain_pp"]) >= 5
        and float(primary["lower"]) > 0
    )
    assert (
        primary["pilots_better"] >= 5
        and landing(test["home", "three"]) >= landing(test["home", "drift"]) - 1
    )
    for file, data in (
        ("outcomes", totals),
        ("pilots", pilots),
        ("costs", bill),
        ("paired", comparisons),
    ):
        save(out / (file + ".csv"), data)
    print(
        "Verified gates, pilots, costs and paired gains.",
        sum(r["episodes"] for r in bill),
        "episodes",
        sum(r["actions"] for r in bill),
        "actions",
        round(sum(float(r["wall_s"]) for r in bill), 2),
        "seconds",
    )
    print(primary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("runs/rebuilt"))
    p.add_argument("--actors", type=Path, default=ACTORS)
    a = p.parse_args()
    report(a.root, a.out, a.actors)
