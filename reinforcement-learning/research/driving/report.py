"""Summarize complete benchmark curves without using test scores for stopping."""

import argparse
import csv
import gzip
import itertools
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev

HERE = Path(__file__).resolve().parent
SEEDS = [88000 + 107 * i for i in range(48)]
GROUPS = {
    "all": range(6, 11),
    "standard": range(6, 9),
    **{str(i): [i] for i in range(6, 11)},
}
METHODS = ("Q", "tuned", "found", "decay")
ARMS = list(itertools.product(METHODS, range(2), range(2))) + [("feedback", 0, 0)]
SCORES = ("val_good", "good", "off", "reward")


def measure(rows):
    stop = next((r for r in rows if r["val_good"] >= 0.90), rows[-1])
    prior = stop["prior_s"] * 1e6
    target = stop["target_s"] * 1e6
    checks = stop["checks_s"] * 1e6
    return {
        "iterations": stop["target_n"] / 256,
        "target_n": stop["target_n"],
        "prior_n": stop["prior_n"],
        "miss": int(stop["val_good"] < 0.90),
        "retest_miss": int(stop["good"] < 0.90),
        "lost_pass": int(stop["val_good"] >= 0.90 and stop["good"] < 0.90),
        "prior_us": prior,
        "target_us": target,
        "train_us": prior + target,
        "checks_us": checks,
        "total_us": prior + target + checks,
        "zero_pct": 100 * rows[0]["good"],
        "selected_pct": 100 * stop["good"],
        "final_pct": 100 * rows[-1]["good"],
        "final_off_pct": 100 * rows[-1]["off"],
        "final_reward": rows[-1]["reward"],
    }


def benchmark(folder):
    path = folder / "roads.csv"
    curves = defaultdict(list)
    with (
        path.open() if path.exists() else gzip.open(folder / "roads.csv.gz", "rt")
    ) as stream:
        for row in csv.DictReader(stream):
            key = row.pop("method"), int(row.pop("prior")), int(row.pop("branch"))
            seed, road = int(row.pop("seed")), int(row.pop("road"))
            curves[key, seed, road].append({k: float(v) for k, v in row.items()})

    expected = set(itertools.product(ARMS, SEEDS, GROUPS["all"]))
    if curves.keys() != expected:
        raise ValueError(f"Unexpected arm, seed or road coverage in {folder}")
    results = {}
    for (arm, seed, road), rows in curves.items():
        method, prior, branch = arm
        steps = [0] if method == "feedback" else list(range(0, 4097, 256))
        if [r["target_n"] for r in rows] != steps or any(
            r["prior_n"] != 2048 * prior for r in rows
        ):
            raise ValueError(f"Incomplete trajectory for {arm} {seed} {road}")
        if method == "found":
            # Both selected programs simplify to the tuned inverse-sqrt schedule.
            control = curves[("decay", prior, branch), seed, road]
            if any(a[k] != b[k] for a, b in zip(rows, control) for k in SCORES):
                raise ValueError("Found policy scores differ from the decay control")
        results[arm, seed, road] = measure(rows)
    return results


def summarize(data, mode):
    for group, roads in GROUPS.items():
        for arm in ARMS:
            samples = [data[arm, seed, road] for seed in SEEDS for road in roads]
            row = {
                "reward": mode,
                "roads": group,
                "method": arm[0],
                "prior": arm[1],
                "branch": arm[2],
                "n": len(samples),
            }
            for key in samples[0]:
                aggregate = (
                    sum if key in ("miss", "retest_miss", "lost_pass") else fmean
                )
                row[key] = aggregate(s[key] for s in samples)
            yield row


def contrasts():
    for b in range(2):
        for p in range(2):
            for left, right in (("tuned", "Q"), ("found", "Q"), ("found", "tuned")):
                yield (left, p, b), (right, p, b)
        for m in METHODS[:3]:
            yield (m, 1, b), (m, 0, b)
            yield (m, b, 1), (m, b, 0)


def paired(data, mode):
    # Average differences within each seed before estimating uncertainty.
    for group, roads in GROUPS.items():
        for left, right in contrasts():
            row = {
                "reward": mode,
                "roads": group,
                "left": "".join(map(str, left)),
                "right": "".join(map(str, right)),
            }
            for metric in (
                "iterations",
                "train_us",
                "total_us",
                "selected_pct",
                "final_pct",
            ):
                deltas = [
                    fmean(
                        data[left, s, r][metric] - data[right, s, r][metric]
                        for r in roads
                    )
                    for s in SEEDS
                ]
                mean = fmean(deltas)
                half = (
                    2.011741 * stdev(deltas) / math.sqrt(len(SEEDS))
                )  # t(.975, df=47)
                row[metric], row[metric + "_low"], row[metric + "_high"] = (
                    mean,
                    mean - half,
                    mean + half,
                )
            yield row


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()}
            )


def interval(row, key):
    values = (row[key], row[key + "_low"], row[key + "_high"])
    mid, lo, hi = (f"{x:+.2f}" if round(x, 2) else "0.00" for x in values)
    return f"{mid} [{lo}, {hi}]"


def report(summary, pairs):
    lines = [
        "# Road learning rules on five held-out roads",
        "",
        "[Design and interpretation](README.md) · [All arms and roads](summary.csv) · [Paired differences](paired.csv)",
        "",
        "## Cost to reach 90% centered or exhaust the budget",
        "",
        (
            "Each row averages 48 matched seeds × 5 roads. One iteration buys 256 simulated transitions. "
            "Stop at the first validation pass, including iteration zero, or charge all 16 iterations on a miss. "
            "Miss counts are out of 240. Retest counts all selected policies below 90% on a separate stream, including capped runs."
        ),
        "",
        (
            "These rows use only the action taken. Prior 1 means a 2,048-transition lesson. Now and late refer to immediate and delayed motion penalties. "
            "Times are mean Mac CPU wall times in microseconds. Total adds the lesson, target learning and validation through selection. "
            "Test scoring, output and one-time rule search are separate. Centered percentages use the test stream at zero target training, at selection and after all 16 iterations."
        ),
        "",
        "| Reward | Rule | Prior | Iterations | Miss | Retest | Lesson µs | Target µs | Checks µs | Total µs | Zero % | Selected % | Final % |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        if r["roads"] == "all" and not r["branch"] and r["method"] in METHODS[:3]:
            lines.append(
                "| {reward} | {method} | {prior} | {iterations:.2f} | {miss} | {retest_miss} | {prior_us:.1f} | {target_us:.1f} | {checks_us:.1f} | {total_us:.1f} | {zero_pct:.2f} | {selected_pct:.2f} | {final_pct:.2f} |".format(
                    **r
                )
            )
    lines += [
        "",
        "## Paired effects",
        "",
        (
            "Left minus right, from scratch with single-action updates unless labeled otherwise. Negative iterations save target training. Positive final points improve centering. "
            "Brackets give approximate 95% t intervals over 48 seed differences, averaging the same roads within each seed. "
            "They condition on these roads and chosen rules, with no correction for multiple comparisons."
        ),
        "",
        "| Reward | Roads | Comparison | Δ iterations | Δ final points |",
        "|---|---|---|---:|---:|",
    ]
    labels = {
        ("tuned00", "Q00"): "Tuned − Q",
        ("found00", "Q00"): "Found − Q",
        ("found00", "tuned00"): "Found − tuned",
        ("found01", "found00"): "Found with alternatives − found",
        ("found10", "found00"): "Found with lesson − found",
    }
    for p in pairs:
        label = labels.get((p["left"], p["right"]))
        if label and (
            p["roads"] == "all"
            or (p["left"] == "found10" and p["roads"] in ("standard", "9", "10"))
        ):
            lines.append(
                f"| {p['reward']} | {p['roads']} | {label} | {interval(p, 'iterations')} | {interval(p, 'final_pct')} |"
            )
    lines += [
        "",
        (
            "Standard covers roads 6–8, road 9 reverses steering and road 10 doubles it. "
            "The paired CSV appends the prior and branch flags in that order to the method. "
            "For example, `found10` uses the lesson and observes one action per step."
        ),
        "",
        "## Counterfactual actions from scratch",
        "",
        (
            "Here the simulator supplies up to three action outcomes under the same disturbance, charging each to the transition budget. "
            "The comparison holds transitions fixed per iteration. It changes the number of states visited and the amount of work shared between actions."
        ),
        "",
        "| Reward | Rule | Iterations | Miss | Retest | Target µs | Total µs | Final % |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        if (
            r["roads"] == "all"
            and r["branch"]
            and not r["prior"]
            and r["method"] in METHODS[:3]
        ):
            lines.append(
                "| {reward} | {method} | {iterations:.2f} | {miss} | {retest_miss} | {target_us:.1f} | {total_us:.1f} | {final_pct:.2f} |".format(
                    **r
                )
            )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "results")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    summary, pairs = [], []
    for mode in ("now", "late"):
        data = benchmark(args.input / mode)
        summary.extend(summarize(data, mode))
        pairs.extend(paired(data, mode))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "paired.csv", pairs)
    (args.output / "REPORT.md").write_text(report(summary, pairs), encoding="utf-8")


if __name__ == "__main__":
    main()
