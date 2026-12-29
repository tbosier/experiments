"""Rebuild the tables and viewer from the saved arrays with NumPy."""

import argparse
import csv
from pathlib import Path

import numpy as np
import protocol as d
import viewer
from analysis_tables import (
    LABEL,
    column,
    differences,
    paired_solo,
    read,
    solo,
    summarize,
    training,
)

ROOT = Path(__file__).resolve().parent


def write(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            lineterminator="\n",
        )
        out.writeheader()
        for row in rows:
            out.writerow(
                {k: f"{v:.9f}" if isinstance(v, float) else v for k, v in row.items()}
            )


def section(rows, game):
    sub = [r for r in rows if r["game"] == game]
    result = [
        "| Start | Pass | Mean updates | Median | New actions | New seconds | Total actions | Total seconds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sub:
        result.append(
            f"| {LABEL[r['arm']]} | {r['passed']}/{r['n']} | {r['updates']:.0f} | {r['median_updates']:.0f} | {r['actions']:,.0f} | {r['seconds']:.3f} | {r['total_actions']:,.0f} | {r['total_seconds']:.3f} |"
        )
    result += [
        "",
        "| Start | Test before | Validation halfway | Test at pass or cap | Test at cap | Old lookup at cap | Moves / optimal | Blocked moves |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sub:
        result.append(
            f"| {LABEL[r['arm']]} | {r['before']:.2%} | {r['validation_half']:.2%} | {r['selected']:.2%} | {r['end']:.2%} | {r['end_lookup']:.2%} | {r['end_length_ratio']:.3f} | {r['end_bumps']:.2f} |"
        )
    return result


def effects(diff, game):
    rows = [
        r
        for r in diff
        if r["game"] == game and r["arm"] == "reader" and r["reference"] == "scratch"
    ]
    table = [
        "| Pairs | Metric | Reader | Scratch | Difference | 95% paired interval |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        key = r["metric"]
        if key not in ("actions", "seconds", "total_seconds", "total_actions", "end"):
            continue
        label = {
            "actions": "Dispatch actions",
            "seconds": "Dispatch seconds",
            "total_seconds": "Seconds incl. lesson",
            "total_actions": "Actions incl. lesson",
            "end": "Full-budget test success",
        }[key]
        group = "All" if r["sample"] == "all" else "Both passed"
        spec = ".2%" if key == "end" else ",.0f" if "actions" in key else ".3f"
        table.append(
            f"| {group} ({r['n']}) | {label} | {r['mean']:{spec}} | {r['reference_mean']:{spec}} | {r['difference']:{spec}} | [{r['low']:{spec}}, {r['high']:{spec}}] |"
        )
    return table


def contents(root, rows, summary, individual, diff):
    setup = read(next((root / "solo").glob("setup-*.json")))
    compiled = read(next((root / "main").glob("setup-*.json")))
    n = compiled["params"]
    costs = sum(r["full_seconds"] for r in rows) / d.GROUP
    tests = read(root / "optimal.json")["freight"]["test"]
    simple = summary[0]
    ref = next(r for r in summary if r["game"] == "freight" and r["arm"] == "reader")
    lines = [
        "# Dispatch maze measurements",
        "",
        f"The shortest legal eight-stop trip averages {tests['mean']:.2f} moves across {tests['n']:,} held-out maps, ranging from {tests['min']} to {tests['max']}. The mean deadline is {tests['deadline']:.2f} moves. A separate breadth-first solver checked both games on all {d.TRAIN + d.VALID + d.TEST:,} maps.",
        "",
        "## How long does one agent take?",
        "",
        "A [follow-up](SOLO.md) ran each policy alone, with 128 simultaneous environments, on 16 new paired seeds. The stopwatch includes every validation check. Stop at the second consecutive check at or above 90%, otherwise charge 512 updates. Pass counts use validation. Test scores use the saved stopping point. Total time adds the measured 256-update lesson for each reader.",
        "",
        "| Start | Pass | Mean updates | Median | New actions | New seconds | Total actions | Total seconds | Test |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("scratch", "reader"):
        a = [r for r in individual if r["arm"] == arm]

        def avg(k, group=a):
            return column(group, k).mean()

        lines.append(
            f"| {LABEL[arm]} | {sum(r['pass'] for r in a)}/{len(a)} | {avg('updates'):.0f} | {np.median(column(a, 'updates')):.0f} | {avg('actions'):,.0f} | {avg('seconds'):.3f} | {avg('total_actions'):,.0f} | {avg('total_seconds'):.3f} | {avg('selected'):.2%} |"
        )
    pair = next(
        r
        for r in diff
        if r["game"] == "solo"
        and r["sample"] == "all"
        and r["metric"] == "total_seconds"
    )
    lines += [
        "",
        f"The complete reader path took less time in {pair['lower']} of {pair['n']} pairs. GPU execution was already warm. In this run, compiling the dispatch training and evaluation functions took {setup['compile_game_s']:.2f} s. Compiling the lesson took another {setup['compile_reader_s']:.2f} s. These are single observations of startup work. Neither includes Python startup, data preparation, initialization or disk writes. A one-off run that also needs to compile the lesson can take longer than starting from scratch.",
        "",
        *effects(diff, "solo"),
        "",
        "## Main experiment",
        "",
        "![Validation success over training](comparison.svg)",
        "",
        f"Four policies trained concurrently per group on one {compiled['device']}. Each time is the elapsed time for the group through that seed’s charged update, without dividing by four. These clocks include rollouts and PPO but exclude validation, setup, model saves and test evaluation. All phases continued through their caps for equal-budget comparisons. They took {costs:.2f} s of synchronized training in total, including the navigation lessons. The recorded dispatch compilation step took {compiled['compile_s']:.2f} s.",
        "",
        f"All starts have {n:,} parameters ({4 * n:,} FP32 bytes). The old reader started at {ref['before_lookup']:.2%} on the original 4,096 lookup cases and cost {ref['pre_actions']:,.0f} actions and {ref['pre_seconds']:.3f} s. The navigator learned a single visible destination in {simple['actions']:,.0f} actions and {simple['seconds']:.3f} s and finished at {simple['end']:.2%} test success. The combined agent pays for both lessons.",
        "",
        "Every update is 8,192 simulator actions. Validation runs at zero and every 16 updates on 1,024 maps. Pick the first checkpoint that confirms two consecutive passes or the final one on failure. Means and medians count failures at the cap. Halfway is at half the update budget. Moves / optimal averages the ratio on successful test episodes at the cap, first within seed, then over seeds. Blocked moves include failed episodes.",
        "",
        "### Four pickups and four deliveries with progress rewards",
        "",
        *section(summary, "freight"),
        "",
        "#### Primary comparison",
        "",
        *effects(diff, "freight"),
        "",
        "### Same task with rewards only at the eight stops",
        "",
        *section(summary, "events"),
        "",
        "### Four deliveries with no pickups",
        "",
        "This easier control has a 192-update budget. Already successful agents must still confirm the zero-update check at update 16.",
        "",
        *section(summary, "route"),
        "",
        "## Reading these numbers",
        "",
        "Differences subtract scratch from reader. Each interval uses 20,000 percentile bootstrap resamples of paired seeds. Percentages in a difference column are absolute differences in rates. The both-passed comparison conditions on success and can select easier seeds. The primary analysis charges misses at the cap, so it estimates cost under a fixed stopping rule. Neither analysis estimates uncapped mean time to eventual success.",
        "",
        "The four-at-once runs share clocks within a group. Their timing intervals describe seed variation with those measured clocks fixed. They do not measure hardware variability. The individual timing study repeats training on the same maps with new seeds. Both studies condition on this specific generator and interface. Secondary comparisons have no multiple-testing correction.",
        "",
        "[Main seeds](trials.csv) · [Validation](curve.csv) · [Summary](summary.csv) · [Solo seeds](solo.csv) · [All paired differences](differences.csv) · [Data guide](REPRODUCE.md)",
        "",
    ]
    return "\n".join(lines)


def main(root, out):
    out.mkdir(parents=True, exist_ok=True)
    rows, curves = training(root)
    summary = list(summarize(rows))
    individual = list(solo(root))
    diff = [*differences(rows), *paired_solo(individual)]
    for name, values in [
        ("trials", rows),
        ("curve", curves),
        ("summary", summary),
        ("solo", individual),
        ("differences", diff),
    ]:
        write(out / (name + ".csv"), values)
    chart = viewer.graphic(curves)
    (out / "comparison.svg").write_text(chart)
    (out / "explorer.html").write_text(viewer.explorer(root, chart))
    (out / "REPORT.md").write_text(contents(root, rows, summary, individual, diff))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT / "results")
    cli.add_argument("--out", type=Path, default=ROOT)
    args = cli.parse_args()
    main(args.root, args.out)
