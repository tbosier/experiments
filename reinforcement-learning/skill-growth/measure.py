"""Build per-student metrics from the archived per-layout outcomes. No learning here."""

import csv
import hashlib
import json
from pathlib import Path

import design as d
import numpy as np
from courses import MIN_INTERACTIONS, N_LESSONS, ROWS, TARGETS

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def csv_out(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()}
            )


def load(folder, seeds, source, parent, budget, maps):
    sub = folder / "main" / str(seeds[0]) / source
    meta = read(sub / "record.json")
    assert meta["seeds"] == list(seeds)
    assert meta["parent"] == parent and meta["name"] == str(
        sub.relative_to(folder / "main")
    )
    assert (
        meta["maps"] == maps and meta["budget"] == budget and meta["block"] == d.BLOCK
    )
    assert sha(sub / "data.npz") == meta["hashes"]["data.npz"]
    with np.load(sub / "data.npz", allow_pickle=False) as z:
        data = dict(z)
    assert data["train"].shape == (budget, d.GROUP, 4)
    assert np.isfinite(data["train"]).all()
    assert len(data["seconds"]) == budget // d.BLOCK
    assert (
        np.isclose(meta["train_s"], sum(data["seconds"]))
        and (data["seconds"] > 0).all()
    )
    for key in ("val", "old", "test", "previous", "zero", "selected"):
        if key in data:
            a = data[key]
            assert a.dtype == np.uint8 and (a <= 160).all()
    return meta, data, meta["hashes"]["policy.safetensors"]


def lesson_rows(data, seed, i, arm, stage, assigned, position=0):
    row = data["old"][i].reshape(N_LESSONS, 64)
    for lesson, x in enumerate(row):
        yield {
            "seed": seed,
            "arm": arm,
            "stage": stage,
            "position": position,
            "lesson": lesson,
            "name": ROWS[lesson][0],
            "taught": int(lesson in assigned),
            "success": float(np.mean(x > 0)),
            "mastered": int(np.mean(x > 0) >= d.THRESHOLD),
        }


def measure(data, i, seed, arm, target, position, upfront, upfront_s, curves):
    val = (data["val"][:, i] > 0).mean(1)
    above = val >= d.THRESHOLD
    hit = np.flatnonzero(above[1:] & above[:-1]) + 1
    k = int(hit[0]) if len(hit) else len(val) - 1
    assert data["index"][i] == k
    assert data["val"].shape == (1 + d.GAME_UPDATES // d.BLOCK, d.GROUP, 96)
    assert (
        data["test"].shape
        == data["zero"].shape
        == data["selected"].shape
        == (d.GROUP, 256)
    )
    if k == len(val) - 1:
        assert np.array_equal(data["test"][i], data["selected"][i])
    assert (data["lanes"][i] == target).all()
    key = {
        "seed": seed,
        "arm": arm,
        "game": target,
        "name": ROWS[target][0],
        "objects": MIN_INTERACTIONS[target - N_LESSONS],
        "position": position,
    }
    times = np.r_[0, np.cumsum(data["seconds"])]
    for n, v in enumerate(val):
        curves.append(
            dict(
                **key,
                updates=d.BLOCK * n,
                actions=d.BLOCK * n * d.ACTIONS,
                train_s=float(times[n]),
                val=float(v),
            )
        )
    return dict(
        **key,
        pre_updates=upfront,
        pre_seconds=upfront_s,
        passed=int(bool(len(hit))),
        charged=k * d.BLOCK,
        actions=k * d.BLOCK * d.ACTIONS,
        seconds=float(times[k]),
        auc=float(np.trapezoid(val) / (len(val) - 1)),
        zero=float((data["zero"][i] > 0).mean()),
        selected=float((data["selected"][i] > 0).mean()),
        final=float((data["test"][i] > 0).mean()),
        train_seconds=float(times[-1]),
    )


def extract(folder):
    maps = read(folder / "maps.json")["sha"]
    sizes = read(folder / "solvability.json")
    assert all(v[0] == v[1] and v[2] <= 160 for v in sizes["rows"].values())
    assert sum(v[0] for v in sizes["rows"].values()) == sizes["unique"]
    scores, curves, drills, history = [], [], [], []
    for first in range(0, len(d.SEEDS), d.GROUP):
        seeds = d.SEEDS[first : first + d.GROUP]
        params = {"scratch": (None, 0, 0.0)}
        for repeat in (False, True):
            parent, _, total = params["six" if repeat else "scratch"]
            for stage in range(2 if repeat else 1, 5):
                label = d.prep(stage, repeat)
                meta, data, parent = load(
                    folder, seeds, label, parent, d.LESSON_UPDATES, maps
                )
                assert meta["stage"] == stage and meta["repeat"] == repeat
                assert meta["streams"] == [100 + stage] * d.GROUP
                total += meta["train_s"]
                params["repeat" if repeat else label] = (
                    parent,
                    stage * d.LESSON_UPDATES,
                    total,
                )
                for i, s in enumerate(seeds):
                    ids = d.schedule(s, stage, repeat)
                    assert np.array_equal(data["lanes"][i], ids)
                    drills.extend(lesson_rows(data, s, i, label, stage, set(ids)))
        zero = {}
        for t in TARGETS:
            for arm in d.CONDITIONS:
                parent, updates, seconds = params[arm]
                meta, data, _ = load(
                    folder, seeds, f"games/{t}-{arm}", parent, d.GAME_UPDATES, maps
                )
                assert (
                    meta["targets"] == [t] * d.GROUP
                    and meta["streams"] == [200 + t] * d.GROUP
                )
                for i, s in enumerate(seeds):
                    scores.append(
                        measure(data, i, s, arm, t, 0, updates, seconds, curves)
                    )
                    if arm == "full":
                        zero[(s, t)] = data["zero"][i]
        for arm in d.SEQUENCES:
            parent, updates, seconds = params["full"]
            games = []
            previous = []
            for pos in range(1, len(TARGETS) + 1):
                meta, data, parent = load(
                    folder, seeds, f"{arm}/{pos}", parent, d.GAME_UPDATES, maps
                )
                targets = [d.games(s, arm)[pos - 1] for s in seeds]
                assert meta["history"] == games and meta["targets"] == targets
                assert meta["streams"] == [200 + t for t in targets]
                for i, s in enumerate(seeds):
                    target = targets[i]
                    if pos == 1:
                        assert np.array_equal(data["zero"][i], zero[(s, target)])
                    scores.append(
                        measure(data, i, s, arm, target, pos, updates, seconds, curves)
                    )
                    drills.extend(lesson_rows(data, s, i, arm, 4, range(24), pos))
                    for j, earlier in enumerate(games):
                        orig = float((previous[j][i] > 0).mean())
                        now = float((data["previous"][j, i] > 0).mean())
                        history.append(
                            {
                                "seed": s,
                                "arm": arm,
                                "position": pos,
                                "learned_at": j + 1,
                                "game": earlier[i],
                                "name": ROWS[earlier[i]][0],
                                "initial": orig,
                                "retained": now,
                                "change": now - orig,
                            }
                        )
                games.append(targets)
                previous.append(data["test"])
                updates += d.GAME_UPDATES
                seconds += meta["train_s"]
    groups = len(d.SEEDS) * len(TARGETS)
    assert len(scores) == groups * (len(d.CONDITIONS) + len(d.SEQUENCES))
    assert len(curves) == len(scores) * (1 + d.GAME_UPDATES // d.BLOCK)
    for t in TARGETS:
        for third in range(3):
            assert (
                sum(
                    t in d.games(s, "balanced")[3 * third : 3 * third + 3]
                    for s in d.SEEDS
                )
                == 2
            )
    return {"trials": scores, "curve": curves, "drills": drills, "retention": history}


def select(rows, **keys):
    return [r for r in rows if all(r[k] == v for k, v in keys.items())]


def mean(rows, key):
    return float(np.mean([r[key] for r in rows]))


def paired(scores):
    """Exact distribution of the bootstrap mean over all six resampled seed histories."""
    import itertools

    samples = np.array(
        list(itertools.product(range(len(d.SEEDS)), repeat=len(d.SEEDS)))
    )
    for a, b in (
        ("full", "scratch"),
        ("full", "repeat"),
        ("full", "eighteen"),
        ("six", "scratch"),
        ("increasing", "full"),
        ("balanced", "full"),
    ):
        for name in ("auc", "zero", "final", "charged", "seconds", "passed"):
            delta = np.array(
                [
                    mean(select(scores, arm=a, seed=s), name)
                    - mean(select(scores, arm=b, seed=s), name)
                    for s in d.SEEDS
                ]
            )
            lo, hi = np.quantile(delta[samples].mean(1), [0.025, 0.975])
            yield dict(
                first=a,
                second=b,
                metric=name,
                difference=float(delta.mean()),
                lo=float(lo),
                hi=float(hi),
                **{f"seed_{s}": float(v) for s, v in zip(d.SEEDS, delta, strict=True)},
            )
