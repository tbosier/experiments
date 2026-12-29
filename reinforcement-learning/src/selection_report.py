"""Regenerate all tables, paired intervals and the figure from recorded evaluations."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from selection_explorer import make, notes
from selection_results import OLD, paired, read, series, validate, write_csv

CURVE = (64, 128, 256, 512, 3072)
NAMES = {
    "former": "Former lander",
    "fresh": "Fresh network",
    "flight": "Flight practice only",
    "reset": "Reset landing outputs",
}
METHODS = {
    "uniform": "Random",
    "balanced": "Balanced by action",
    "unstable": "Most unstable",
    "coverage": "Coverage",
    "weighted": "Weighted coverage",
}


def exact(split, history, steps):
    return (
        (split, "start", history, 0, "", None)
        if not steps
        else (
            (split, "exact", history, steps, "", 256)
            if split == "archived"
            else (split, "synthetic", history, steps, "uniform", 256)
        )
    )


def sel(method, history="former", split="confirm", source="real", n=64):
    return split, source, history, 512, method, n


def group(rows, spec, metric="landing"):
    return series(rows, *spec, metric=metric)


def rate(rows, spec, metric="landing"):
    return mean(group(rows, spec, metric).values())


def fmt(x):
    return f"{x * 100:.2f}%"


def scores(rows, spec):
    return " | ".join(fmt(rate(rows, spec, key)) for key in ("landing", "flight"))


def compare(rows, a, b, metric="landing"):
    return paired(group(rows, a, metric), group(rows, b, metric))


def ci(stats):
    return f"{stats['mean']:+.2f} [{stats['low']:+.2f}, {stats['high']:+.2f}]"


def milestone(rows, split):
    """Count pilots only once even if they pass at several different checkpoints."""
    lines = [
        "",
        "At which checkpoint did each pilot first reach 90% on **both** games? Counts below use the same tests as above. A student can subsequently fall below 90%.",
        "",
        "| Student | 0 | 64 | 128 | 256 | 512 | 3,072 | Never observed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, label in NAMES.items():
        rates = [group(rows, exact(split, name, k), "both90") for k in (0, *CURVE)]
        remaining = set(rates[0])
        assert all(r.keys() == remaining for r in rates)
        counts = []
        for check in rates:
            reached = {s for s in remaining if check[s]}
            counts.append(len(reached))
            remaining.difference_update(reached)
        counts.append(len(remaining))
        lines.append(f"| {label} | " + " | ".join(map(str, counts)) + " |")
    return lines


def contents(root, rows):
    """Post-hoc description of the stored FP16 targets, weighted by notebook."""
    scores_by_key = {
        (r["seed"], r["notes"], r["method"], r["draw"]): r["landing"]
        for r in rows
        if r["history"] == "former"
        and r["split"] == "confirm"
        and r["source"] == "real"
    }
    by_method = defaultdict(list)
    details = []
    for seed in read(root / "confirm/protocol.json")["seeds"]:
        path = root / f"confirm/{seed}/real.json"
        x = notes(path.with_suffix(".safetensors"))
        for entry in read(path)["entries"]:
            for count in (16, 64):
                preferred = x[entry["index"], :count, 8:].argmax(-1)
                hist = [int((preferred == i).sum()) for i in range(4)]
                key = (seed, count, entry["method"], entry["draw"])
                sample = {
                    "seed": seed,
                    "method": entry["method"],
                    "draw": entry["draw"],
                    "notes": count,
                    "coast": hist[0],
                    "left": hist[1],
                    "main": hist[2],
                    "right": hist[3],
                    "landing": scores_by_key[key],
                }
                by_method[count, entry["method"]].append(sample)
                details.append(sample)
    write_csv(root / "contents.csv", details)
    lines = [
        "",
        "## Which actions survived selection?",
        "",
        "A post-hoc check counts the highest stored action score in each real note. A missing action may still have a useful score in the other examples. The counts describe an association. They do not isolate why selection works. Each pilot supplied five random draws and one notebook per coverage rule.",
        "",
        "| Notes | Rule | Missing either side jet | Missing both | Mean side-jet examples |",
        "|---|---|---:|---:|---:|",
    ]
    for count in (16, 64):
        for method in ("uniform", "coverage", "weighted"):
            cases = by_method[count, method]
            missing = sum(min(c["left"], c["right"]) == 0 for c in cases)
            both = sum(c["left"] + c["right"] == 0 for c in cases)
            ratio = mean(c["left"] + c["right"] for c in cases)
            lines.append(
                f"| {count} | {METHODS[method]} | {missing}/{len(cases)} | {both}/{len(cases)} | {ratio:.1f} |"
            )
    lines += [
        "",
        "[Inspect each notebook](contents.csv) or open [the offline viewer](explorer.html) in a browser.",
    ]
    return lines


def per_pilot(rows):
    """Show teacher quality and recovery without dropping weak source policies."""
    original = group(rows, ("reference", "separate", "former", 0, "", None))
    arms = [
        group(rows, sel(method, n=k))
        for k in (64, 16)
        for method in ("uniform", "coverage", "weighted")
    ]
    assert all(set(a) == set(original) for a in arms)
    lines = [
        "",
        "## How well did the original pilots land?",
        "",
        f"The intact landing teachers reached 90% on {sum(x >= 0.9 for x in original.values())} of {len(original)} seeds. The fixed PPO budget left some teachers weak. Imitation can reproduce a teacher's mistakes. Similar scores alone cannot show whether two pilots make the same decisions.",
        "",
        "<details><summary>Show all landing rates on the same 100 test starts for each pilot</summary>",
        "",
        "The first column of scores uses the unmodified landing teacher. The rest are former landers after 512 updates. Random scores average five draws.",
        "",
        "| Pilot | Original | Random 64 | Coverage 64 | Weighted 64 | Random 16 | Coverage 16 | Weighted 16 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seed, intact in original.items():
        rates = [intact] + [a[seed] for a in arms]
        lines.append(f"| {seed} | " + " | ".join(f"{x:.1%}" for x in rates) + " |")
    return [*lines, "", "</details>"]


def pairs(rows):
    records = []
    for split in ("archived", "confirm"):
        for steps in CURVE:
            for other in ("fresh", "flight", "reset"):
                yield_args = (split, steps, 256, "former", other)
                for metric in ("landing", "flight"):
                    result = compare(
                        rows,
                        exact(split, "former", steps),
                        exact(split, other, steps),
                        metric,
                    )
                    records.append((*yield_args, metric, result, "synthetic"))
    for split in ("screen", "confirm"):
        for a, b in (
            ("weighted", "uniform"),
            ("weighted", "coverage"),
            ("coverage", "uniform"),
            ("former", "flight"),
        ):
            specs = [
                sel("uniform", h, split) if h in NAMES else sel(h, split=split)
                for h in (a, b)
            ]
            for metric in ("landing", "flight"):
                records.append(
                    (
                        split,
                        512,
                        64,
                        a,
                        b,
                        metric,
                        compare(rows, *specs, metric),
                        "real",
                    )
                )
    for method1, method2, h, n in (
        ("weighted", "uniform", "former", 16),
        ("coverage", "uniform", "former", 16),
        ("weighted", "coverage", "former", 16),
        ("weighted", "weighted", "flight", 16),
        ("weighted", "weighted", "flight", 64),
    ):
        for metric in ("landing", "flight"):
            diff = compare(rows, sel(method1, n=n), sel(method2, h, n=n), metric)
            records.append(
                (
                    "confirm",
                    512,
                    n,
                    method1,
                    method2 if h == "former" else "weighted-flight",
                    metric,
                    diff,
                    "real",
                )
            )
    return [
        {
            "split": split,
            "source": source,
            "steps": steps,
            "notes": n,
            "left": a,
            "right": b,
            "metric": metric,
            **{key: round(float(x), 7) for key, x in stats.items()},
        }
        for split, steps, n, a, b, metric, stats, source in records
    ]


def draw(rows, path):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 870" role="img" aria-labelledby="title desc">',
        '<title id="title">Landing success after offline practice</title>',
        '<desc id="desc">Different starting networks receive the same 256 synthetic examples. Below, selection methods choose 16 or 64 examples from gameplay. All bars show the 32 new pilots.</desc>',
        '<rect width="980" height="870" rx="15" fill="#f7f9fc"/>',
        '<g font-family="system-ui,sans-serif">',
    ]
    dark = "#102f42"
    shade = "#456173"
    blue = "#326490"
    green = "#087e72"
    amber = "#b86827"

    def label(x, y, txt, size=15, color=dark, weight=500, anchor="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{txt}</text>'
        )

    def bar(x, y, w, h, color):
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w:.1f}" height="{h}" fill="{color}" rx="2"/>'
        )

    label(32, 43, "Can a newcomer learn from the same 256 examples?", 25, weight=680)
    label(
        32,
        72,
        "Each student also practices a second game, Drift Relay. Higher is better in both games.",
        16,
        shade,
    )
    arms = [("fresh", amber), ("flight", blue), ("former", green)]
    for index, (name, color) in enumerate(arms):
        x = [34, 224, 463][index]
        bar(x, 93, 15, 15, color)
        label(x + 23, 106, NAMES[name], 16)
    label(32, 146, "Offline updates", 16, weight=650)
    label(201, 146, "Landing success", 16, weight=650)
    label(590, 146, "Flight success", 16, weight=650)

    def show(x, y, v, col, h=15):
        bar(x, y, 283, h, "#e4eaf1")
        bar(x, y, 283 * v, h, col)
        label(x + 348, y + h / 2 + 5, f"{v * 100:.1f}%", 15, dark, 620, anchor="end")

    for i, k in enumerate(CURVE):
        y = 164 + i * 71
        label(32, y + 33, f"{k:,}" + (" *" if k in (128, 256) else ""), 17, weight=600)
        for j, (name, color) in enumerate(arms):
            key = exact("confirm", name, k)
            show(201, y + 20 * j, rate(rows, key), color)
            show(590, y + 20 * j, rate(rows, key, "flight"), color)
    label(
        32,
        538,
        "* Added after seeing early results. Each bar averages 32 pilots with the same practice budget.",
        15,
        shade,
    )
    bar(32, 563, 916, 1, "#cbd9e1")
    label(32, 605, "Which gameplay examples should a pilot keep?", 24, weight=680)
    label(
        32,
        633,
        "Landing success after 512 updates. All students had previously learned to land and then practiced flight.",
        16,
        shade,
    )
    label(32, 671, "Selection rule", 16, weight=650)
    label(201, 671, "16 examples · exploratory", 16, weight=650)
    label(590, 671, "64 examples · planned", 16, weight=650)
    for i, (method, col) in enumerate(
        [("uniform", amber), ("coverage", blue), ("weighted", green)]
    ):
        y = 691 + 42 * i
        label(32, y + 17, METHODS[method], 15, weight=560)
        for x, n in ((201, 16), (590, 64)):
            show(x, y, rate(rows, sel(method, n=n)), col, 23)
    label(
        32,
        841,
        "100 landing starts and 512 flight courses per policy. Random selection averages five draws per pilot.",
        15,
        shade,
    )
    path.write_text("\n".join([*parts, "</g></svg>", ""]))


def render(root, rows):
    plans = read(root / "confirm/protocol.json")
    n = len(plans["seeds"])
    replicated = sum(
        read(root / f"archived/{seed}/index.json")["replicated"] for seed in OLD
    )
    lines = [
        "# Do the memories teach the skill on their own?",
        "",
        "[Design](DESIGN.md) · [Original proposal](PLAN.md) · [Per-trial scores](scores.csv) · [Paired differences](differences.csv) · [Model files](checkpoints.csv)",
        "",
        "![The two main comparisons](comparison.svg)",
        "",
        "Each policy gets 100 held-out LunarLander-v3 starts and 512 Drift Relay courses. Success means a positive landing terminal reward or all 12 beacons. The reward check requires mean return of at least 200 on each of two separate sets of 16 validation starts. Starts are paired within a seed. When comparing students we give them identical examples and targets.",
        "",
        "The original checkpoints were 0, 64, 512 and 3,072 offline updates. We added [128 and 256](FOLLOWUP.md) after seeing early results. All four histories reproduced the surrounding weights exactly for each pilot. These are fixed-budget comparisons. We did not measure the exact update on which each pilot first passed.",
        "",
    ]
    for split, title, detail in [
        (
            "archived",
            "The original six notebooks",
            f"These are the original synthetic examples, with fresh tests. The flight teacher originally inherited landing knowledge. Former landers reproduced both archived weight checkpoints exactly for {replicated} of six seeds.",
        ),
        (
            "confirm",
            f"{n} new pairs with independently trained flight teachers",
            "These students see 256 uniform examples from a new synthetic pool per seed. The new flight teachers learned with PPO from scratch. Every student receives identical flight targets from a third student that only studied flight.",
        ),
    ]:
        lines += [
            f"## {title}",
            "",
            detail,
            "",
            "| Starting weights | Offline updates | Landing | Flight | Mean landing return | Passed reward check | Both ≥90% |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for steps in (0, *CURVE):
            for history, label in NAMES.items():
                key = exact(split, history, steps)
                tests = group(rows, key, "pass")
                joint = group(rows, key, "both90")
                lines.append(
                    f"| {label} | {steps:,} | {scores(rows, key)} | {rate(rows, key, 'return'):.1f} | {sum(tests.values())}/{len(tests)} | {sum(joint.values())}/{len(joint)} |"
                )
        lines += [
            "",
            "Each difference below is former minus the other student in landing percentage points. Brackets give a 95% paired bootstrap interval over pilots.",
            "",
            "| Other student | 64 | 128 | 256 | 512 | 3,072 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name in ("fresh", "flight", "reset"):
            contrasts = [
                ci(compare(rows, exact(split, "former", k), exact(split, name, k)))
                for k in CURVE
            ]
            lines.append(f"| {NAMES[name]} | " + " | ".join(contrasts) + " |")
        lines.extend(milestone(rows, split))
        lines.append("")
    lines += [
        "## Do the right answers matter?",
        "",
        "These controls use the six original pilot pairs. Shuffling rotates all answers by 127 places. Omitting the landing objective leaves only flight rehearsal.",
        "",
        "| Student | Landing supervision | Landing at 512 | Flight at 512 | Landing at 3,072 | Flight at 3,072 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for h in ("former", "fresh"):
        for source in ("exact", "shuffled", "none"):
            spec = lambda k, s=source, hist=h: ("archived", s, hist, k, "", None)
            lines.append(
                f"| {NAMES[h]} | {source} | {scores(rows, spec(512))} | {scores(rows, spec(3072))} |"
            )
    lines += [
        "",
        "## Selecting 64 examples from actual play",
        "",
        f"All {n} new pilots supplied 4,096 gameplay observations before the students learned flight. Each result is after 512 offline updates. We averaged five random draws per pilot. Both coverage selectors are deterministic given their input and perturbation seed.",
        "",
        "| Student | Rule | Landing | Flight | Mean return |",
        "|---|---|---:|---:|---:|",
    ]
    for method, h in (
        ("uniform", "flight"),
        ("uniform", "former"),
        ("coverage", "former"),
        ("weighted", "former"),
    ):
        spec = sel(method, h)
        lines.append(
            f"| {NAMES[h]} | {METHODS[method]} | {scores(rows, spec)} | {rate(rows, spec, 'return'):.1f} |"
        )
    lines += [
        "",
        "| Paired difference in points | Landing [95% interval] | Flight [95% interval] | Landing wins / losses / ties |",
        "|---|---:|---:|---:|",
    ]
    for label, a, b in (
        (
            "Former minus flight-only, before practice",
            exact("confirm", "former", 0),
            exact("confirm", "flight", 0),
        ),
        ("Weighted coverage minus random", sel("weighted"), sel("uniform")),
        ("Coverage minus random", sel("coverage"), sel("uniform")),
        ("Weighted minus coverage", sel("weighted"), sel("coverage")),
        ("Former minus flight-only, random", sel("uniform"), sel("uniform", "flight")),
        (
            "Weighted minus pre-rehearsal",
            sel("weighted"),
            exact("confirm", "former", 0),
        ),
    ):
        diff = compare(rows, a, b)
        flight = compare(rows, a, b, "flight")
        lines.append(
            f"| {label} | {ci(diff)} | {ci(flight)} | {diff['wins']} / {diff['losses']} / {n - diff['wins'] - diff['losses']} |"
        )
    primary = compare(rows, sel("weighted"), sel("uniform"))
    guard = compare(rows, sel("weighted"), sel("uniform"), "flight")
    plan = plans["selection"]
    success = (
        primary["mean"] >= 100 * plan["min_gain"]
        and primary["low"] > 0
        and guard["low"] > -100 * plan["flight_margin"]
    )
    lines += [
        "",
        f"The proposed practical test **{'passed' if success else 'did not pass'}**. We required an average landing gain of at least five points over random, a positive lower interval bound, and a flight lower bound above −2 points. The history comparison uses uniform 64-note samples. All other selector and size comparisons are exploratory.",
        "",
        "## What if we keep just 16 examples?",
        "",
        "We chose this [exploratory follow-up](FOLLOWUP.md) after seeing four early pilots. We saved the first 16 examples of each existing 64-note order and gave the students the same number of updates. Both student types saw identical weighted examples at each size.",
        "",
        "| Notes | Student | Selection | Landing | Flight | Mean return |",
        "|---|---|---|---:|---:|---:|",
    ]
    for k, h, m in [
        (16, "former", "uniform"),
        (16, "former", "coverage"),
        (16, "former", "weighted"),
        (16, "flight", "weighted"),
        (64, "former", "weighted"),
        (64, "flight", "weighted"),
    ]:
        spec = sel(m, h, n=k)
        lines.append(
            f"| {k} | {NAMES[h]} | {METHODS[m]} | {scores(rows, spec)} | {rate(rows, spec, 'return'):.1f} |"
        )
    lines += [
        "",
        "| Landing difference in points | Mean [95% interval] |",
        "|---|---:|",
    ]
    for title, a, b in [
        ("Weighted minus random, 16", sel("weighted", n=16), sel("uniform", n=16)),
        ("Coverage minus random, 16", sel("coverage", n=16), sel("uniform", n=16)),
        ("Weighted minus coverage, 16", sel("weighted", n=16), sel("coverage", n=16)),
        (
            "Former minus flight-only, weighted 16",
            sel("weighted", n=16),
            sel("weighted", "flight", n=16),
        ),
        (
            "Former minus flight-only, weighted 64",
            sel("weighted"),
            sel("weighted", "flight"),
        ),
    ]:
        lines.append(f"| {title} | {ci(compare(rows, a, b))} |")
    lines += [
        "",
        "## How much do the examples cost?",
        "",
        "The screen used six archived pilots. Each cell shows landing / flight percentage after 512 updates. Headers give the uncompressed FP16 payload for one notebook. Random and balanced results average five draws per pilot.",
        "",
        "| Pool | Selection | 16 · 384 B | 64 · 1,536 B | 256 · 6,144 B |",
        "|---|---|---:|---:|---:|",
    ]
    for src in ("real", "synthetic"):
        for method, name in METHODS.items():
            results = [
                scores(rows, sel(method, split="screen", source=src, n=k)).replace(
                    " | ", " / "
                )
                for k in (16, 64, 256)
            ]
            lines.append(f"| {src} | {name} | " + " | ".join(results) + " |")
    pilot = compare(
        rows, sel("weighted", split="screen"), sel("uniform", split="screen")
    )
    lines += [
        "",
        f"The six-pilot standard deviation for weighted minus random at 64 gameplay notes was {pilot['sd']:.2f} points. The new study used a fixed {n}-pair budget. Its observed paired standard deviation was {primary['sd']:.2f} points. Interpret the interval as achieved precision. Only source pilots were resampled, with 10,000 bootstrap draws.",
        "",
        "## Keeping the complete networks",
        "",
        "The following references use the same new pilots and tests. Separate pilots use the intact landing network and a separately distilled 412-byte flight model. Full rehearsal can query a saved 19,984-byte landing pilot for fresh synthetic targets.",
        "",
        "| Method | Persistent landing examples or teacher | Deployed weights | Landing | Flight |",
        "|---|---:|---:|---:|---:|",
    ]
    for desc, size, bytes_, spec in (
        (
            "Keep both pilots",
            "Included in weights",
            "20,396",
            ("reference", "separate", "former", 0, "", None),
        ),
        (
            "Full rehearsal, 512 updates",
            "19,984",
            "20,500",
            ("reference", "teacher", "former", 512, "", None),
        ),
        (
            "Full rehearsal, 3,072 updates",
            "19,984",
            "20,500",
            ("reference", "teacher", "former", 3072, "", None),
        ),
        ("Weighted gameplay, 512 updates", "1,536", "20,500", sel("weighted")),
        (
            "Random synthetic, 512 updates",
            "6,144",
            "20,500",
            exact("confirm", "former", 512),
        ),
    ):
        lines.append(f"| {desc} | {size} | {bytes_} | {scores(rows, spec)} |")
    lines.extend(per_pilot(rows))
    lines.extend(contents(root, rows))
    lines.extend(timing(root, rows, plans["seeds"]))
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")


def timing(root, rows, seeds):
    info = [read(root / f"confirm/{s}/real.json") for s in seeds]
    train = [read(root / f"confirm/{s}/index.json") for s in seeds]
    exact_runs = [read(root / f"archived/{s}/index.json") for s in OLD]
    costs = read(root / "prep/lessons.json")["learning_s"]
    prep = mean(read(root / f"prep/{s}/ppo.json")["seconds"] for s in seeds)
    prior = read(root / "prep/independent/run.json")
    transfer = read(root / "prep/transfer.json")
    lines = [
        "",
        "## Timing on the RTX 5090",
        "",
        "Only the six original notebooks were timed one student at a time. These are mean cumulative optimizer seconds, excluding data preparation, setup, testing and checkpoint writes.",
        "",
        "| Student | 64 updates | 128 | 256 | 512 | 3,072 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for h, name in NAMES.items():
        seconds = [rate(rows, exact("archived", h, k), "training_s") for k in CURVE]
        lines.append(f"| {name} | " + " | ".join(f"{v:.4f}" for v in seconds) + " |")
    lines += [
        "",
        f"Preparing shared inputs for the archived notebooks took {mean(d['inputs_s'] for d in exact_runs):.3f} s per pilot, with {exact_runs[0]['setup_s']:.2f} s of one-time optimizer and graph setup. Intermediate timings come from a separate replay of the same trajectory. Other workloads were active on this machine. The evaluation time for each policy is recorded separately.",
        "",
        "For the new pilots, stage timing includes the following costs.",
        "",
        f"- Both lessons for all {len(seeds)} seeds ran in parallel in {sum(costs.values()):.2f} s. Each had 98,304 lesson actions. An additional 65,536 full-game PPO actions took {prep:.2f} s per pilot on average.",
        f"- Flight PPO for all {len(seeds)} seeds ran in parallel in {prior['train_seconds']:.2f} s, with 262,144 actions per teacher. The subsequent {transfer['steps']:,} flight-only updates took {transfer['seconds']:.2f} s for all {transfer['n_students']} students combined.",
        f"- Collecting 4,096 real states and labeling them took {mean(d['collection_s'] + d['label_s'] for d in info):.3f} s per pilot. After collection, choosing 64 notes took {1000 * mean(d['times']['uniform-0'] for d in info):.3f} ms for uniform, {1000 * mean(d['times']['coverage-0'] for d in info):.2f} ms for coverage and {1000 * mean(d['times']['weighted-0'] for d in info):.2f} ms for weighted coverage. Peak allocated GPU memory during selection was {max(d['peak_cuda'] for d in info) / 2**20:.1f} MiB including resident tensors.",
        f"- For each seed, {train[0]['batch_size']} separate students rehearsed in parallel. Running the batch to 512 updates took {rate(rows, sel('weighted'), 'training_s'):.3f} s on average plus {mean(d['target_s'] for d in train):.3f} s to make all the flight targets and {train[0]['setup_s']:.2f} s of one-time setup. Peak allocated GPU memory was {max(d['peak_cuda'] for d in train) / 2**20:.1f} MiB. The batch timing is shared by its rows in the CSV.",
        "",
        f"The results contain {len(rows):,} scored checkpoints. Including validation, Box2D scoring alone used {sum(r['eval_actions'] for r in rows):,} actions. No scoring data enters the loss. Recovery uses zero new simulator actions for training. The real-data notebooks require the earlier collection actions.",
    ]
    return lines


def run(root):
    rows = validate(root)
    write_csv(root / "differences.csv", pairs(rows))
    draw(rows, root / "comparison.svg")
    make(root)
    render(root, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
