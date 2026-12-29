"""Summarize mixed-task runs from stored measurements without loading any actors."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

NAMES = {
    "mixed": "Joint, width 64",
    "wide": "Joint, width 249",
    "prep_mixed": "Childhood → joint",
    "sequence": "Childhood → one town at a time",
    "sleep": "Childhood → one town at a time + sleep",
}


def load_runs(folder):
    cfg = json.loads((folder / "config.json").read_text())
    raw = []
    for seed in cfg["seeds"]:
        with np.load(folder / f"{seed}.npz") as f:
            raw.append(dict(f))
    return cfg, raw


def write_scores(folder, table):
    with (folder / "scores.csv").open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(table)


def first_pass_report(folder, fixed):
    cfg, raw = load_runs(folder)
    assert not set(fixed["seeds"]).intersection(cfg["seeds"])
    target = cfg["target"]
    rows = [
        "",
        "## How fast can one joint policy pass every town?",
        "",
        f"On {len(raw)} new seeds we checked {cfg['valid']} validation trips per town after each town update. Training stopped the first time all ten towns reached {target:.0%} in the same check, or at {cfg['budget']:,} training actions. Then we tested the chosen weights once on {cfg['test']} separate trips per town. All means include any runs reaching the limit. [Per-seed costs and scores](stop/scores.csv)",
        "",
        "| Method | Passed validation | Prep updates | Town updates | Training actions | Train s | Check actions | Check s | Train + check s | Test success | Passed all ten on test |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    table = [
        [
            "seed",
            "method",
            "passed",
            "prep_updates",
            "town_updates",
            "training_actions",
            "prep_s",
            "town_s",
            "train_s",
            "check_actions",
            "check_s",
            "train_and_check_s",
            "test_success",
            "weakest_town",
            "passed_test",
        ]
    ]
    for m in cfg["methods"]:
        stats = []
        for seed, z in zip(cfg["seeds"], raw, strict=True):
            passed, prep, steps, acts, times, checks, checks_s, val, test = (
                z[m + "_" + k]
                for k in (
                    "passed",
                    "prep",
                    "steps",
                    "actions",
                    "times",
                    "validation_actions",
                    "validation_s",
                    "validation",
                    "test",
                )
            )
            hits = (val >= target).all(1)
            assert len(hits) == steps and not hits[:-1].any() and hits[-1] == passed
            assert acts[-1] <= cfg["budget"] and (passed or acts[-1] == cfg["budget"])
            assert (times[:, 2] == 0).all() and 0 <= test.min() <= test.max() <= 1
            seconds = times[-1].sum()
            record = [
                int(passed),
                int(prep),
                int(steps),
                int(acts[-1]),
                *times[-1, :2],
                seconds,
                int(checks),
                float(checks_s),
                seconds + checks_s,
                test.mean(),
                test.min(),
                int(test.min() >= target),
            ]
            stats.append(record)
            table.append([seed, m, *record])
        x = np.array(stats)
        a = x.mean(0)
        rows.append(
            f"| {NAMES[m]} | {int(x[:, 0].sum())}/{len(raw)} | {a[1]:.0f} | {a[2]:.2f} | {a[3]:,.0f} | {a[6]:.3f} | {a[7]:,.0f} | {a[8]:.3f} | {a[9]:.3f} | {a[10]:.2%} | {int(x[:, -1].sum())}/{len(raw)} |"
        )
    write_scores(folder, table)
    return rows


def report(folder):
    cfg, raw = load_runs(folder)
    methods = cfg["methods"]
    metrics = {}
    table = [
        [
            "seed",
            "method",
            "checkpoint",
            "parameters",
            "prep_updates",
            "town_updates",
            "sleep_steps",
            "training_actions",
            "prep_s",
            "town_s",
            "sleep_s",
            "total_s",
            "test_success",
            "weakest_town",
        ]
    ]
    rows = [
        "# One policy for all ten towns",
        "",
        "[Design and interpretation](README.md) · [Per-seed measurements](scores.csv) · [Training code](../../src/child_mixed.py) · [Earlier sequential study](../REPORT.md)",
        "",
        f"Each method gets {cfg['budget']:,} training actions, including any preparation. Each run ends with one network. We tested that network on the same {cfg['test']:,} held-out trips in each town. Values average {len(raw)} paired runs on an {cfg['device']}. Lower times and higher success rates are better.",
        "",
        "| Method | Weight bytes | PPO updates | Offline steps | Prep s | Towns s | Sleep s | Total s | Success | Weakest town |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    detail = []
    for m in methods:
        prefix = m + "_"

        def values(key, prefix=prefix):
            return np.stack([z[prefix + key] for z in raw])

        steps = int(values("steps")[0])
        prep = int(values("prep")[0])
        replay = int(values("offline")[0])
        params = int(values("parameters")[0])
        acts = values("actions")
        times = values("times")
        assert (acts[:, steps - 1] == cfg["budget"]).all()
        assert np.isfinite(times).all() and (np.diff(times, axis=1) >= 0).all()
        assert (np.diff(acts, axis=1) > 0).all()
        test = values("test")
        assert np.all((0 <= test) & (test <= 1))
        p, t, s = times[:, steps - 1].mean(0)
        metrics[m] = test.astype(float).mean(1)
        rows.append(
            f"| {NAMES[m]} | {4 * params:,} | {prep + steps} | {replay} | {p:.3f} | {t:.3f} | {s:.3f} | {p + t + s:.3f} | {test.mean():.2%} | {test.min(1).mean():.2%} |"
        )
        if m in ("mixed", "wide"):
            checks = (("common", cfg["shared"]), ("test", steps), ("end", cfg["extra"]))
        else:
            checks = (("test", steps),)
        for key, k in checks:
            scores = values(key)
            timing = times[:, k - 1]
            for seed, cost, sec, v in zip(
                cfg["seeds"], acts[:, k - 1], timing, scores, strict=True
            ):
                table.append(
                    [
                        seed,
                        m,
                        key,
                        params,
                        prep,
                        k,
                        replay,
                        int(cost),
                        *sec,
                        sec.sum(),
                        v.mean(),
                        v.min(),
                    ]
                )
            if len(checks) > 1:
                detail.append(
                    f"| {NAMES[m]} | {k} | {acts[:, k - 1].mean():,.0f} | {timing.sum(1).mean():.3f} | {scores.mean():.2%} | {scores.min(1).mean():.2%} | {(scores.min(1) >= cfg['target']).mean():.1%} |"
                )
    rows += [
        "",
        "Weakest town is the mean of the minimum of each run’s ten success rates. PPO updates include lessons. Each PPO update does three optimizer steps. The joint runs can revisit all towns throughout training. The sequential runs lose direct access to previous towns.",
        "",
        "## Does more joint training help?",
        "",
        "The first checkpoint uses the same 1,920 town trips as the prepared agents. The second spends the same total number of actions. The last extends training. All ten means the fraction of seeds reaching at least 80% on every town at the same checkpoint.",
        "",
        "| Method | PPO updates | Mean actions | Train s | Success | Weakest town | All ten |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *detail,
        "",
        "## Paired comparisons at equal actions",
        "",
        "The table subtracts the small joint model’s score from each alternative. A positive value favors the alternative. The intervals resample whole paired seeds 10,000 times.",
        "",
        "| Alternative | Success change in percentage points, 95% interval |",
        "|---|---:|",
    ]
    indices = np.random.default_rng(73291).integers(len(raw), size=(10000, len(raw)))
    for m in methods[1:]:
        delta = 100 * (metrics[m] - metrics["mixed"])
        lo, hi = np.quantile(delta[indices].mean(1), (0.025, 0.975))
        rows.append(f"| {NAMES[m]} | {delta.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] |")
    if (folder / "stop").is_dir():
        rows.extend(first_pass_report(folder / "stop", cfg))
    (folder / "REPORT.md").write_text("\n".join(rows) + "\n")
    write_scores(folder, table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
