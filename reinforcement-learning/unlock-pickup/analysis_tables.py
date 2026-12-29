"""CPU-light archive checks and paired summaries. No JAX, models or simulations."""

import csv
import itertools
import json
from pathlib import Path
from statistics import mean

import numpy as np

LABELS = {
    "scratch": "Scratch",
    "movement": "Movement",
    "key": "Unlock only",
    "empty": "Empty hand",
    "full": "Full hand",
    "joint": "Joint",
    "reset": "Reset action layer",
    "restart": "Restart scratch",
}
MIX = {
    "scratch": [0, 0, 0, 0, 128],
    "movement": [128, 0, 0, 0, 0],
    "key": [0, 128, 0, 0, 0],
    "empty": [0, 64, 64, 0, 0],
    "full": [0, 64, 32, 32, 0],
    "joint": [0, 16, 8, 8, 96],
}
MIX.update(reset=MIX["full"], restart=MIX["scratch"])
PHASES = {
    "main": (range(301, 307), tuple(LABELS)[:-1]),
    "confirmation": (range(401, 413), ("scratch", "empty", "full", "restart")),
}
ROOT = Path(__file__).resolve().parent
STEP = 8192


def read(file):
    return json.loads(file.read_text())


def write(file, rows):
    with file.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        for r in rows:
            out.writerow(
                {k: round(v, 9) if isinstance(v, float) else v for k, v in r.items()}
            )


def metrics(a):
    assert a.shape in ((128, 11), (512, 11))
    assert np.isfinite(a).all() and np.isin(a[:, 0], [0, 1]).all()
    assert (a[:, 1] >= 1).all() and (a[:, 1] <= 288).all()
    assert np.all(a[a[:, 0] == 0, 1] == 288)
    assert np.all(a[a[:, 0] > 0, 2:6] > 0)
    np.testing.assert_allclose(a[:, 10], a[:, 0] * (1 - 0.9 * a[:, 1] / 288), atol=2e-7)
    return {
        "success": float(a[:, 0].mean()),
        "moves": float(a[:, 1].mean(dtype=float)),
        "key": float((a[:, 2] > 0).mean()),
        "opened": float((a[:, 3] > 0).mean()),
        "freed": float((a[:, 4] > 0).mean()),
        "doorway": float((a[:, 5] > 0).mean()),
        "crossed": float((a[:, 6] > 0).mean()),
        "empty_drops": float(a[:, 7].mean(dtype=float)),
        "early_drops": float(a[:, 8].mean(dtype=float)),
        "blocked": float(a[:, 9].mean(dtype=float)),
        "reward": float(a[:, 10].mean(dtype=float)),
    }


def lessons(a):
    assert a.shape == (1552, 11)
    x = a[16:, 0].reshape(3, 512)
    return {
        "navigate": float(a[:16, 0].mean()),
        "unlock": float(x[0].mean()),
        "collect": float(x[1].mean()),
        "exchange": float(x[2].mean()),
        "old": float(x.mean(dtype=float)),
    }


def online(root):
    trials, curve = [], []
    for phase, (seeds, arms) in PHASES.items():
        for arm in arms:
            for base in seeds[::3]:
                folder = root / phase / f"{arm}-{base}"
                meta = read(folder / "curve.json")
                assert (
                    meta["seeds"] == list(range(base, base + 3))
                    and meta["arms"] == [arm] * 3
                )
                first = 128 if arm == "reset" else 0
                start = 0 if arm in ("scratch", "joint", "restart") else 128
                records = meta["rows"]
                assert [r["step"] for r in records] == list(range(first, 513, 32))
                seconds = 0.0
                if first:
                    parent = read(folder.parent / f"full-{base}" / "curve.json")[
                        "rows"
                    ][:5]
                    assert parent[-1]["sha"] == meta["parent"]
                    seconds = sum(x["train_s"] for x in parent)
                by_seed = [[] for _ in range(3)]
                for r in records:
                    step = r["step"]
                    counts = (
                        MIX[arm] if step <= 128 or arm == "joint" else MIX["scratch"]
                    )
                    assert r["lanes"] == [counts] * 3
                    seconds += r["train_s"]
                    with np.load(
                        folder / f"scores-{step:03d}.npz", allow_pickle=False
                    ) as z:
                        val = z["val"]
                        assert val.shape == (3, 128, 11)
                        if step > first:
                            assert (
                                r["train_s"] > 0
                                and z["train"].shape == (32, 3, 4)
                                and np.isfinite(z["train"]).all()
                            )
                        if step == 128:
                            before = z["lessons"]
                        if step == 512:
                            test, greedy, after = z["test"], z["greedy"], z["lessons"]
                    for i in range(3):
                        target = (
                            step * 6144
                            if arm == "joint"
                            else max(0, step - start) * STEP
                        )
                        row = dict(
                            phase=phase,
                            arm=arm,
                            seed=base + i,
                            updates=step,
                            total_actions=step * STEP,
                            target_actions=target,
                            train_s=seconds,
                            val_s=r["val_s"],
                            **metrics(val[i]),
                        )
                        curve.append(row)
                        by_seed[i].append(row)
                for i, rows in enumerate(by_seed):
                    start_row = next(r for r in rows if r["updates"] == start)
                    prep = next(r for r in rows if r["updates"] == 128)
                    passing = next(
                        (
                            b
                            for a, b in itertools.pairwise(rows)
                            if a["updates"] >= start
                            and min(a["success"], b["success"]) >= 0.8
                        ),
                        None,
                    )
                    cap = passing or rows[-1]
                    vals = [r["success"] for r in rows if r["updates"] >= 128]
                    assert len(vals) == 13
                    trials.append(
                        dict(
                            phase=phase,
                            arm=arm,
                            seed=base + i,
                            passed=int(passing is not None),
                            confirm_update=cap["updates"] if passing else None,
                            charged_updates=cap["updates"],
                            charged_actions=cap["total_actions"],
                            charged_target=cap["target_actions"],
                            charged_s=cap["train_s"],
                            full_s=seconds,
                            post128_auc=float(np.trapezoid(vals, dx=1 / 12)),
                            zero_shot=start_row["success"],
                            at128=prep["success"],
                            greedy=float(greedy[i, :, 0].mean()),
                            **metrics(test[i]),
                            **{f"before_{k}": v for k, v in lessons(before[i]).items()},
                            **lessons(after[i]),
                        )
                    )
    return trials, curve


def offline(root, trials):
    records = []
    for base in (301, 304):
        folder = root / "sleep" / str(base)
        info = read(folder / "memory.json")
        assert info["seeds"] == list(range(base, base + 3))
        for k in (2, 16, 64):
            for history in ("return", "fresh"):
                group = folder / f"{history}-{k}"
                data = read(group / "sleep.json")
                assert data["notes"] == 128 * k and data["book_bytes"] == k * 128 * 62
                assert [r["step"] for r in data["rows"]] == [64, 256, 512]
                for r in data["rows"]:
                    with np.load(group / f"scores-{r['step']:03d}.npz") as z:
                        test, prior = z["test"], z["lessons"]
                    for i in range(3):
                        source = pick(trials, "main", "full")[i + base - 301]
                        assert source["seed"] == base + i
                        records.append(
                            dict(
                                seed=base + i,
                                history=history,
                                steps=r["step"],
                                notes=128 * k,
                                bytes=data["book_bytes"],
                                train_s=r["seconds"],
                                original=source["success"],
                                original_old=source["old"],
                                **metrics(test[i]),
                                **lessons(prior[i]),
                            )
                        )
    return records


def history_test(root, trials):
    rows = []
    for phase, (seeds, _) in PHASES.items():
        for base in seeds[::3]:
            z = np.load(root / "probe" / f"{phase}-{base}.npz")
            stats = z["stats"]
            assert stats.shape == (3, 3, 512, 9)
            for i in range(3):
                start = stats[0, i]
                solved = start[:, 0] == 1
                r = pick(trials, phase, "full")[base + i - seeds[0]]
                assert solved.mean() == r["success"] and r["seed"] == base + i
                rows.append(
                    {
                        "phase": phase,
                        "seed": base + i,
                        "intact": r["success"],
                        "no_hidden": float(stats[1, i, :, 0].mean()),
                        "no_history": float(stats[2, i, :, 0].mean()),
                        "solved": int(solved.sum()),
                        "actions_won": int(start[solved, 1].sum()),
                        "opened_before_drop": int((start[solved, 4] == 0).sum()),
                        "doorway_before_drop": int(start[solved, 7].sum()),
                        "tried_pickup_first": int(start[solved, 8].sum()),
                    }
                )
    return rows


def pick(rows, phase, arm):
    return sorted(
        (r for r in rows if r["phase"] == phase and r["arm"] == arm),
        key=lambda r: r["seed"],
    )


def avg(rows, key):
    return mean(r[key] for r in rows)


def paired(a, b, field):
    assert [r["seed"] for r in a] == [r["seed"] for r in b]
    diff = np.asarray([x[field] - y[field] for x, y in zip(a, b, strict=True)]) * 100
    sim = np.random.default_rng(7297).choice(diff, size=(10000, len(diff))).mean(axis=1)
    low, high = np.percentile(sim, [2.5, 97.5])
    return {
        "mean": float(diff.mean()),
        "low": float(low),
        "high": float(high),
        "wins": int((diff > 0).sum()),
        "losses": int((diff < 0).sum()),
        "ties": int((diff == 0).sum()),
    }


def paired_results(trials):
    rows = []
    for phase, (_, arms) in PHASES.items():
        for ref in arms:
            if ref == "full":
                continue
            for metric in ("post128_auc", "success", "at128"):
                rows.append(
                    dict(
                        phase=phase,
                        reference=ref,
                        metric=metric,
                        **paired(
                            pick(trials, phase, "full"),
                            pick(trials, phase, ref),
                            metric,
                        ),
                    )
                )
    return rows
