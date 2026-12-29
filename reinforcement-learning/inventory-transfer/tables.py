"""Recompute all estimates from the policies' score ledgers. No accelerator required."""

import design as d
import measure as a
import numpy as np

NAMES = {
    "standard": "Base stock",
    "adaptive": "Backup-aware rule",
    "scratch": "Scratch",
    "single": "One warehouse",
    "mixed": "Two, four or six",
}
METHODS = tuple(NAMES)


def check(values):
    assert np.isfinite(values).all()
    assert (values[..., 0] > 0).all()
    np.testing.assert_allclose(
        values[..., 9] + values[..., 1], values[..., 0], rtol=1e-5
    )
    assert (values[..., 1] + values[..., 2] <= values[..., 0]).all()


def metrics(data):
    check(data)
    by = a.stats(data)
    return {
        **a.pooled(data),
        "network_pass": a.covered(data).mean(),
        "p10_fill": np.quantile(by["fill"], 0.1),
        "p10_on_time": np.quantile(by["on_time"], 0.1),
    }


def load(root):
    for name, h in (
        a.read(root / "hashes.json").items() if (root / "hashes.json").exists() else []
    ):
        assert a.sha(root / name) == h, name
    rows, paths, trips, coverage, retention = [], [], [], [], []
    meta = a.read(root / "rules.json")
    assert a.sha(root / "rules.npz") == meta["sha"]
    with np.load(root / "rules.npz") as rules, np.load(root / "coverage.npz") as fresh:
        panels = rules["panels"]
        grid = rules["grid"]
        assert a.choose(grid, panels) == meta["chosen"]
        limit = a.pooled(panels[meta["chosen"]["standard"]])["cost"]
        benchmark = a.pooled(rules["standard"])["cost"]
        cases = rules["standard"][:, 0]
        hidden = fresh["standard"][0, :, 0]

        def test_case(key, tag, i, data):
            assert data.shape == (d.TEST, len(d.METRICS))
            np.testing.assert_array_equal(data[:, 0], cases)
            stats = metrics(data)
            ok = stats["fill"] >= d.FILL and stats["on_time"] >= d.ONTIME
            trips.append(
                {
                    **key,
                    "stage": tag,
                    "index": i,
                    **stats,
                    "both_service": int(ok),
                    "all_targets": int(ok and stats["cost"] <= benchmark),
                }
            )

        def frontier(key, panel, hits, selected, allowed=None):
            picks = a.coverage_choice(panel, hits, limit, allowed)
            for factor, raw, ix in zip(a.BUDGETS, selected, picks, strict=True):
                assert ix >= 0
                np.testing.assert_array_equal(raw[:, 0], hidden)
                coverage.append(
                    {
                        **key,
                        "budget": factor,
                        "index": ix,
                        "validation_cost": a.pooled(panel[ix])["cost"],
                        "validation_pass": hits[ix] / d.VALID,
                        **metrics(raw),
                    }
                )

        for rule, i in meta["chosen"].items():
            key = {"arm": rule, "seed": 0}
            test_case(key, "stop", i, rules[rule])
            frontier(
                key,
                panels,
                fresh["grid"],
                fresh[rule],
                grid[:, 3] == 0 if rule == "standard" else None,
            )
        for arm, size in d.ARM.items():
            for seed in d.SEEDS:
                key = {"arm": arm, "seed": seed}
                f = root / str(seed) / arm
                record = a.read(f / "record.json")
                assert (
                    record["seed"] == seed
                    and record["arm"] == arm
                    and record["rules"] == meta["sha"]
                )
                for name, h in record["files"].items():
                    assert a.sha(f / name) == h
                with np.load(f / "raw.npz") as z:
                    v = z["validation"]
                    check(v)
                    assert np.isfinite(z["training"]).all()
                    assert len(z["training"]) == d.CAP
                    if size:
                        assert (
                            len(z["lesson"]) == d.PRIOR
                            and np.isfinite(z["lesson"]).all()
                        )
                    times = np.r_[0.0, np.cumsum(z["seconds"])]
                    elapsed = z["elapsed"]
                    assert (elapsed >= times).all() and (np.diff(elapsed) > 0).all()
                    assert (np.diff(times) > 0).all() and len(v) == 1 + d.CAP // d.BLOCK
                    hits = fresh[f"{seed}_{arm}_hits"]
                    frontier(key, v, hits, fresh[f"{seed}_{arm}"])
                    cut = a.stopping(v, limit)
                    assert cut == record["stopping"]
                    index = cut["stop"]
                    prior = d.PRIOR if size else 0
                    pre = record["lesson_s"]
                    assert (pre > 0) == bool(size)
                    num = d.BLOCK * index
                    work = d.DAYS * d.BATCH
                    rows.append(
                        {
                            **key,
                            "pass": int(cut["hit"]),
                            "service_updates": cut["service"] * d.BLOCK,
                            "updates": num,
                            "new_days": num * work,
                            "train_s": times[index],
                            "seconds": elapsed[index],
                            "prior_updates": prior,
                            "prior_s": pre,
                            "total_updates": num + prior,
                            "total_days": (num + prior) * work,
                            "train_including_lesson": times[index] + pre,
                            "total_seconds": elapsed[index] + pre,
                            "cap_seconds": elapsed[-1],
                        }
                    )
                    for i, point in enumerate(v):
                        paths.append(
                            {
                                **key,
                                "updates": d.BLOCK * i,
                                "seconds": elapsed[i],
                                "pass": int(
                                    a.service(point)
                                    and a.pooled(point)["cost"] <= limit
                                ),
                                "network_pass": hits[i] / d.VALID,
                                **a.pooled(point),
                            }
                        )
                    indices = {
                        "zero": 0,
                        "stop": index,
                        "best": cut["best"],
                        "equal": (d.CAP - prior) // d.BLOCK,
                        "end": d.CAP // d.BLOCK,
                    }
                    assert record["selected"] == indices
                    for tag, i in indices.items():
                        test_case(key, tag, i, z["test_" + str(i)])
                    for old in (d.SINGLE, d.SMALL):
                        for phase in ("zero", "end"):
                            retention.append(
                                {
                                    **key,
                                    "stage": phase,
                                    "lesson_size": old,
                                    **metrics(z[f"old_{old}_{phase}"]),
                                }
                            )
    return {
        "trials": rows,
        "curve": paths,
        "scores": trips,
        "service": coverage,
        "retention": retention,
    }


def take(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def avg(rows, key):
    assert rows
    return np.mean([r[key] for r in rows])


def differences(tables):
    rng = np.random.default_rng(13991)
    ids = rng.integers(0, len(d.SEEDS), (20000, len(d.SEEDS)))

    def compare(rows, stage, fields):
        for arm, ref in (
            ("mixed", "scratch"),
            ("single", "scratch"),
            ("mixed", "single"),
        ):
            x, y = take(rows, arm=arm), take(rows, arm=ref)
            for group in (x, y):
                assert tuple(row["seed"] for row in group) == d.SEEDS
            for field in fields:
                delta = np.array(
                    [u[field] - v[field] for u, v in zip(x, y, strict=True)]
                )
                lo, hi = np.quantile(delta[ids].mean(-1), [0.025, 0.975])
                yield {
                    "stage": stage,
                    "arm": arm,
                    "reference": ref,
                    "metric": field,
                    "mean": avg(x, field),
                    "ref_mean": avg(y, field),
                    "difference": delta.mean(),
                    "low": lo,
                    "high": hi,
                    "lower": (delta < 0).sum(),
                    "equal": (delta == 0).sum(),
                    "higher": (delta > 0).sum(),
                }

    yield from compare(
        tables["trials"],
        "training",
        [
            "service_updates",
            "updates",
            "new_days",
            "train_s",
            "seconds",
            "total_updates",
            "total_days",
            "train_including_lesson",
            "total_seconds",
        ],
    )
    fields = ["fill", "on_time", "cost", "short_lines", "network_pass"]
    for phase in ("zero", "stop", "end", "best", "equal"):
        yield from compare(take(tables["scores"], stage=phase), phase, fields)
    for b in a.BUDGETS:
        yield from compare(take(tables["service"], budget=b), f"budget_{b}", fields)
