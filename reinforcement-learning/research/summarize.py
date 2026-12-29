"""Rebuild the CUDA decision and memory tables using the Python standard library."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev


def load(d, f):
    with (d / f).open() as fd:
        return list(csv.DictReader(fd))


def select(x, **kw):
    return [r for r in x if all(str(v) == r[k] for k, v in kw.items())]


def avg(x, k):
    return mean(float(r[k]) for r in x)


def pc(x, k):
    return f"{100 * avg(x, k):.2f}"


def delta(x, y, key, scale):
    d = {r["seed"]: float(r[key]) for r in x}
    v = [scale * (d[r["seed"]] - float(r[key])) for r in y]
    assert len(v) == len(d) == 12
    h = 2.201 * stdev(v) / math.sqrt(len(v))
    m = mean(v)
    return f"{m:+.2f} [{m - h:+.2f}, {m + h:+.2f}]"


def emit(data, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text("\n".join(data) + "\n")


def decision(d, out):
    trials = load(d, "trials.csv")
    test = load(d, "test.csv")
    curves = load(d, "curves.csv")
    system = json.loads((d / "system.json").read_text())
    assert system["file_bytes"] == (d / "models.safetensors").stat().st_size
    assert len(trials) == 96 and len(curves) == 96 * 33
    tags = [
        "none+ppo",
        "none+branch",
        "none+independent",
        "ppo+ppo",
        "ppo+branch",
        "branch+ppo",
        "branch+branch",
        "independent+independent",
    ]
    lines = [
        "# Dispenser results",
        "",
        "Each row averages 12 pairs. The first name is the lesson and the second is how the agent practiced on arrival. A pass requires 95% successful fills and at most 35% probes on validation. All methods get 1,024 simulated action outcomes per update. Counts include the lesson only in the total columns.",
        "",
        "| Method | Passes | New updates | New ms | Total updates | Total outcomes | Total ms | Validation ms | Test % | Test probes % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag in tags:
        t = select(trials, method=tag)
        s = select(test, method=tag, world="arrival")
        assert len(t) == len(s) == 12
        for x in t:
            c = select(curves, method=tag, seed=x["seed"])
            assert [int(v["k"]) for v in c] == list(range(0, 129, 4))
            good = [
                y
                for y in c
                if float(y["success"]) >= 0.95 and float(y["checks"]) <= 0.35
            ]
            assert bool(good) == bool(int(x["qualified"]))
            v = good[0] if good else c[-1]
            assert int(x["updates"]) == int(v["k"])
            assert float(x["seconds"]) == float(v["seconds"])
            assert int(x["total_actions"]) == int(x["total_updates"]) * 1024
        lines.append(
            f"| {tag} | {round(sum(float(x['qualified']) for x in t))} | {avg(t, 'updates'):.2f} | {1000 * avg(t, 'seconds'):.3f} | {avg(t, 'total_updates'):.2f} | {avg(t, 'total_actions'):,.0f} | {1000 * avg(t, 'total_s'):.3f} | {1000 * avg(t, 'validation_s'):.3f} | {pc(s, 'success')} | {pc(s, 'checks')} |"
        )
    lines += [
        "",
        "## First attempts and robustness",
        "",
        "Percent successful. Arrival and end refer to the changed distribution before and after 128 updates. Lesson, new and reversed refer to the selected checkpoint. The first column is the no-update result even for a fresh agent.",
        "",
        "| Method | Arrival | End | Old lesson | New gaps | Reversed sign |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for tag in tags:
        lines.append(
            "| "
            + tag
            + " | "
            + " | ".join(
                pc(select(test, world=w, method=tag), "success")
                for w in ["arrival_0", "arrival_128", "lesson", "new", "replaced"]
            )
            + " |"
        )
    lines += [
        "",
        "## Which policy should actually be used?",
        "",
        "On arrival, utility equals the chance of success minus 0.14 times the rate of extra releases. The overshoot column counts errors above 5 mL. Maximum possible error is far below the 50 mL headroom. This setup cannot assess actual spills.",
        "",
        "| Policy | Success % | Extra release % | Success without test % | Overshoot % | Utility |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for tag in ["fixed", "never", "always", "information", "rule", *tags]:
        s = select(test, world="arrival", method=tag)
        assert len(s) == 12 and avg(s, "overflow") == 0
        lines.append(
            "| "
            + tag
            + " | "
            + " | ".join(
                pc(s, k)
                for k in ["success", "checks", "no_probe_success", "over_target"]
            )
            + f" | {avg(s, 'utility'):.4f} |"
        )
    lines += [
        "",
        "## Paired differences from fresh PPO",
        "",
        "Intervals are two-sided 95% Student t intervals for differences over 12 independent seed pairs. Times exclude validation. Negative time favors the listed method.",
        "",
        "| Method | New ms | Total ms | Success points | Probe points |",
        "|---|---:|---:|---:|---:|",
    ]
    for tag in tags[1:]:
        ds = []
        for src, key, scale in [
            (trials, "seconds", 1000),
            (trials, "total_s", 1000),
            (select(test, world="arrival"), "success", 100),
            (select(test, world="arrival"), "checks", 100),
        ]:
            ds.append(
                delta(select(src, method=tag), select(src, method=tags[0]), key, scale)
            )
        lines.append("| " + tag + " | " + " | ".join(ds) + " |")
    emit(lines, out)


def memory(d, out):
    x = load(d / "results", "links.csv")
    y = load(d / "consolidation", "sleep.csv")
    z = load(d / "routing", "routing.csv")
    c = load(d / "consolidation", "costs.csv")
    assert len(x) == 8 * 7 * 5 and len(y) == 12 * 12 * 8 and len(z) == 12 * 2 * 6
    lines = [
        "# Linked recall and offline learning",
        "",
        "## Finding a related calibration",
        "",
        "Accuracy before taking any diagnostic action. Eight paired seeds and 2,048 questions per test per seed. Timings cover 128 supervised updates of 256 examples each. Inference is the mean time to answer a batch of 2,048 with eight devices. Fixed readers use no learned weights.",
        "",
        "| Reader | Basic % | 32 devices % | Rescaled % | Noisy % | Replaced % | 90% passes | Train ms | Infer ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag in dict.fromkeys(r["method"] for r in x):
        s = select(x, method=tag)
        v = select(s, world="same")
        assert len(v) == 8
        rates = [
            pc(select(s, world=k), "accuracy")
            for k in ["same", "larger", "rescaled", "noisy", "replacement"]
        ]
        n = sum(int(r["first90"]) >= 0 for r in v) if int(v[0]["model_bytes"]) else "—"
        lines.append(
            "| "
            + tag
            + " | "
            + " | ".join(rates)
            + f" | {n} | {1000 * avg(v, 'train_s'):.2f} | {avg(v, 'inference_ms_2048'):.3f} |"
        )
    lines += [
        "",
        "## From experience to weights",
        "",
        "12 independent batches of 1,024 histories. Rate of predicting remaining volume within 5 mL. Each visit adds one calibration. Related devices share the underlying calibration and have no local exception. Return visits include exceptional devices. Old and unrelated tests use different calibrations.",
        "",
        "| Method | Related 1 | Related 4 | Related 12 | Return 12 | Notes erased | Old | Unrelated | Notes kept | 12 fits ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag in dict.fromkeys(r["method"] for r in y):
        s = select(y, method=tag)
        v = select(s, visit=12)
        assert len(v) == 12
        rates = [pc(select(s, visit=k), "unseen") for k in [1, 4, 12]] + [
            pc(v, k) for k in ["remembered", "stripped", "old", "unrelated"]
        ]
        lines.append(
            "| "
            + tag
            + " | "
            + " | ".join(rates)
            + f" | {avg(v, 'notes'):.2f} | {12000 * avg(select(c, method=tag), 'seconds'):.3f} |"
        )
    lines += [
        "",
        f"The 128-example source fit averaged {1000 * avg(select(c, method='initial'), 'seconds'):.3f} ms per batch. Fitting times include GPU computation for the entire batch of 1,024 histories. Measurement, testing and file output are separate.",
        "",
        "## Restart with two calibrations",
        "",
        "A separate process loaded the source and robustly fitted weights. Both equipment families are equally common. Each has 64 fresh queries per history. The supplied noisy family label is right 90% of the time. An early test reveals the true remaining volume to within 0.5 mL.",
        "",
        "| Choice | Source % | Related % | Mean % | Extra tests % |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in dict.fromkeys(r["method"] for r in z):
        s = select(z, method=k)
        assert len(s) == 24
        vals = [pc(select(s, family=f), "success") for f in ["old", "related"]] + [
            pc(s, "success"),
            pc(s, "probes"),
        ]
        lines.append("| " + k + " | " + " | ".join(vals) + " |")
    emit(lines, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).parent)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    decision(args.root / "transfer/results", args.out / "transfer/REPORT.md")
    memory(args.root / "memory", args.out / "memory/REPORT.md")
