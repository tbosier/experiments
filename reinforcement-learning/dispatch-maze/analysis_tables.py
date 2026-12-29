"""Offline analysis. Only the simulator and the independent replays need CUDA."""

import json
from pathlib import Path

import numpy as np
import protocol as d
from archive import sha

OLD = Path(__file__).resolve().parent.parent / "delayed-recall/results"
LABEL = {
    "scratch": "Scratch",
    "reader": "Reader",
    "frozen": "Frozen reader",
    "nav": "Navigator",
    "both": "Both",
}
TAGS = ("before", "selected", "end")


def read(path):
    return json.loads(path.read_text())


def inspect(folder, mode, arm, seeds, maps, parents):
    meta = read(folder / "record.json")
    assert meta["maps"] == maps and meta["seeds"] == list(seeds)
    assert meta["variant"] == mode and meta["arm"] == arm and meta["parents"] == parents
    assert meta["block"] == d.BLOCK and meta["limit"] == d.BUDGET[mode]
    for name, h in meta["files"].items():
        if name in ("data.npz", "end.safetensors") or (folder / name).exists():
            assert sha(folder / name) == h
    return meta


def training(root):
    maps = sha(root / "layouts.npz")
    assert read(root / "layouts.json")["sha"] == maps
    with np.load(root / "layouts.npz") as layouts:
        ids = np.sort(layouts["docks"][:, :, 0] * 9 + layouts["docks"][:, :, 1], axis=1)
        geom = np.column_stack((layouts["gates"], ids))
        assert len(np.unique(geom, axis=0)) == len(ids) == d.TRAIN + d.VALID + d.TEST
        opt = {k: layouts[k][-d.TEST :].sum(1) for k in ("legs", "extended")}
        opt["single"] = layouts["legs"][-d.TEST :, 0]
        opt["route"] = opt["legs"]
    with np.load(OLD / "test/trials.npz") as t:
        answer = t["answer"]
    with np.load(root / "recall.npz") as f:
        recalled = dict(f)
    records, curves = [], []
    for a in range(0, len(d.SEEDS), d.GROUP):
        seeds = d.SEEDS[a : a + d.GROUP]
        home = root / "main" / str(seeds[0])
        archive = OLD / "main/notes" / str(seeds[0]) / "short"
        old = read(archive / "record.json")
        assert old["seeds"] == list(seeds) and old["files"]["end.safetensors"] == sha(
            archive / "end.safetensors"
        )
        lesson = inspect(home / "lesson/single", d.LESSON, "single", seeds, maps, {})
        for mode, arms in {d.LESSON: ("single",), **d.TRIALS}.items():
            game = d.NAMES[mode]
            best = opt[
                "single"
                if mode == d.LESSON
                else "route"
                if mode == d.ROUTE
                else "extended"
            ]
            deadline = np.minimum(d.CAP, best + (best + 1) // 2 + 4)
            for arm in arms:
                pre_s, pre_actions, parents = 0.0, 0, {}
                if arm in ("reader", "both", "frozen"):
                    parents["reader"] = old["files"]["end.safetensors"]
                    pre_s += old["train_s"]
                    pre_actions += old["updates"] * old["steps_per_update"]
                if arm in ("nav", "both"):
                    parents["nav"] = lesson["files"]["end.safetensors"]
                    pre_s += lesson["train_s"]
                    pre_actions += lesson["limit"] * d.ACTIONS
                folder = home / game / arm
                meta = inspect(folder, mode, arm, seeds, maps, parents)
                with np.load(folder / "data.npz") as z:
                    val = z["validation"][..., 0].mean(2)
                    times = np.r_[0.0, np.cumsum(z["seconds"])]
                    assert np.all(np.diff(times) > 0) and np.isclose(
                        times[-1], meta["train_s"]
                    )
                    assert len(times) == 1 + meta["limit"] // d.BLOCK == len(val)
                    assert z["metrics"].shape == (meta["limit"], d.GROUP, 4)
                    ok = val >= d.THRESHOLD
                    pair = ok[1:] & ok[:-1]
                    selection = np.where(
                        pair.any(0), 1 + pair.argmax(0), len(times) - 1
                    )
                    np.testing.assert_array_equal(selection, z["index"])
                    raw = {tag: z[tag] for tag in TAGS}
                    assert all(x.shape == (d.GROUP, d.TEST, 4) for x in raw.values())
                    rec = (recalled[f"{seeds[0]}-{game}-{arm}"] == answer).mean(2)
                    if arm == "frozen":
                        assert np.all(rec == rec[:1])
                        w = z["readout"]
                        assert (w == w[:1]).all()
                for j, seed in enumerate(seeds):
                    key = {"game": game, "arm": arm, "seed": seed}
                    end = selection[j]
                    updates = int(end * d.BLOCK)
                    actions = updates * d.ACTIONS
                    row = {
                        **key,
                        "pass": int(pair[:, j].any()),
                        "updates": updates,
                        "actions": actions,
                        "seconds": times[end],
                        "pre_actions": pre_actions,
                        "pre_seconds": pre_s,
                        "total_actions": pre_actions + actions,
                        "total_seconds": pre_s + times[end],
                        "full_seconds": times[-1],
                        "full_with_validation": meta["train_and_val_s"],
                        "validation_auc": np.trapezoid(val[:, j]) / (len(val) - 1),
                        "validation_half": val[(len(val) - 1) // 2, j],
                    }
                    for i, tag in enumerate(TAGS):
                        wins, ticks, stops, bumps = raw[tag][j].T
                        won = wins.astype(bool)
                        assert (ticks <= deadline).all() and (
                            ticks[won] >= best[won]
                        ).all()
                        assert (ticks[~won] == deadline[~won]).all()
                        assert (
                            won
                            == (
                                stops
                                == (
                                    8
                                    if mode >= d.FREIGHT
                                    else 1
                                    if mode == d.LESSON
                                    else 4
                                )
                            )
                        ).all()
                        row[tag] = won.mean()
                        row[tag + "_lookup"] = rec[i, j]
                        row[tag + "_stops"] = stops.mean()
                        row[tag + "_bumps"] = bumps.mean()
                        row[tag + "_length_ratio"] = (
                            (ticks[won] / best[won]).mean() if won.any() else None
                        )
                    records.append(row)
                    for k, t in enumerate(times):
                        curves.append(
                            {
                                **key,
                                "updates": k * d.BLOCK,
                                "actions": k * d.BLOCK * d.ACTIONS,
                                "seconds": t,
                                "validation": val[k, j],
                            }
                        )
    return records, curves


def column(rows, name):
    return np.asarray([x[name] for x in rows], dtype=float)


def summarize(rows):
    for mode, arms in {d.LESSON: ("single",), **d.TRIALS}.items():
        game = d.NAMES[mode]
        for arm in arms:
            runs = [r for r in rows if r["game"] == game and r["arm"] == arm]
            assert tuple(r["seed"] for r in runs) == d.SEEDS
            means = {
                k: np.nanmean(column(runs, k))
                for k in runs[0]
                if k not in ("game", "arm", "seed", "pass")
                and any(r[k] is not None for r in runs)
            }
            yield {
                "game": game,
                "arm": arm,
                "passed": sum(r["pass"] for r in runs),
                "n": len(runs),
                "median_updates": np.median(column(runs, "updates")),
                **means,
            }


def differences(rows):
    # Same seed resample across conditions, no episode-level pseudoreplication.
    rng = np.random.default_rng(51931)
    for mode, arms in d.TRIALS.items():
        game = d.NAMES[mode]
        groups = {
            arm: [r for r in rows if r["game"] == game and r["arm"] == arm]
            for arm in arms
        }
        for arm, ref in [(a, "scratch") for a in arms[1:]] + [
            (a, "reader") for a in ("both", "frozen") if a in arms
        ]:
            a, b = groups[arm], groups[ref]
            for sample in ("all", "passed_both"):
                use = (
                    np.ones(len(a), bool)
                    if sample == "all"
                    else (column(a, "pass") * column(b, "pass")).astype(bool)
                )
                metrics = (
                    "pass",
                    "updates",
                    "actions",
                    "seconds",
                    "total_actions",
                    "total_seconds",
                    "validation_auc",
                    "validation_half",
                    "before",
                    "selected",
                    "end",
                    "end_lookup",
                )
                yield from paired(a, b, use, sample, metrics, rng)


def paired(a, b, use, sample, metrics, rng):
    game, arm, ref = a[0]["game"], a[0]["arm"], b[0]["arm"]
    n = use.sum()
    if not n:
        return
    indices = rng.integers(0, n, (20000, n))
    for name in metrics:
        x, y = column(a, name)[use], column(b, name)[use]
        delta = x - y
        lo, hi = np.quantile(delta[indices].mean(1), [0.025, 0.975])
        yield {
            "game": game,
            "arm": arm,
            "reference": ref,
            "sample": sample,
            "n": n,
            "metric": name,
            "mean": x.mean(),
            "reference_mean": y.mean(),
            "difference": delta.mean(),
            "low": lo,
            "high": hi,
            "lower": int((delta < 0).sum()),
            "higher": int((delta > 0).sum()),
            "equal": int((delta == 0).sum()),
        }


def solo(root):
    layout = sha(root / "layouts.npz")
    for seed in d.SOLO:
        folder = root / "solo" / str(seed)
        record = read(folder / "record.json")
        assert record["maps"] == layout and record["seed"] == seed
        assert record["order"] == (
            ["reader", "scratch"] if seed % 2 else ["scratch", "reader"]
        )
        for name, digest in record["files"].items():
            if not name.endswith(".msgpack") or (folder / name).exists():
                assert sha(folder / name) == digest
        with np.load(folder / "data.npz") as data:
            assert record["pre_actions"] == 294912 and data["prior"].shape == (
                65,
                1,
                1024,
            )
            assert 0 < data["prior_seconds"].sum() <= record["pre_s"]
            for arm in ("scratch", "reader"):
                val = data[arm + "_validation"].mean(-1)
                n = len(val) - 1
                hit = val >= d.THRESHOLD
                pair = hit[1:] & hit[:-1]
                assert not pair[:-1].any() and (pair[-1] or n * d.BLOCK == d.LIMIT)
                elapsed = record[arm + "_s"]
                seconds = data[arm + "_seconds"]
                assert len(seconds) == n and 0 < seconds.sum() <= elapsed
                pre = record["pre_s"] if arm == "reader" else 0.0
                count = record["pre_actions"] if arm == "reader" else 0
                yield {
                    "game": "solo",
                    "arm": arm,
                    "seed": seed,
                    "pass": int(pair[-1]),
                    "updates": n * d.BLOCK,
                    "actions": n * d.BLOCK * d.ACTIONS,
                    "train_only": seconds.sum(),
                    "seconds": elapsed,
                    "pre_actions": count,
                    "pre_seconds": pre,
                    "total_seconds": elapsed + pre,
                    "total_actions": n * d.BLOCK * d.ACTIONS + count,
                    "validation": val[-1],
                    "selected": data[arm + "_test"][:, 0].mean(),
                }


def paired_solo(rows):
    a, b = ([r for r in rows if r["arm"] == arm] for arm in ("reader", "scratch"))
    assert all(tuple(r["seed"] for r in group) == d.SOLO for group in (a, b))
    for sample in ("all", "passed_both"):
        use = (
            np.ones(len(a), bool)
            if sample == "all"
            else (column(a, "pass") * column(b, "pass")).astype(bool)
        )
        if use.any():
            metrics = (
                "pass",
                "updates",
                "actions",
                "seconds",
                "total_actions",
                "total_seconds",
                "selected",
            )
            yield from paired(a, b, use, sample, metrics, np.random.default_rng(81122))
