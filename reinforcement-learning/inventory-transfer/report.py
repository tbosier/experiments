"""Regenerate the inventory reports with Python and NumPy alone."""

import argparse
import csv
from pathlib import Path

import design as d
import measure as a
import numpy as np
import viewer
from tables import METHODS, NAMES, avg, differences, load, take

ROOT = Path(__file__).resolve().parent


def cost_table(rows, methods, first="Start"):
    lines = [
        f"| {first} | Fill | On time | Short lines | Businesses passing | Buying | Storage | Freight | Total |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in methods:
        data = take(rows, arm=arm)
        rates = [
            f"{avg(data, k):.3%}"
            for k in ("fill", "on_time", "short_lines", "network_pass")
        ]
        cost = [
            f"{avg(data, k):.4f}" for k in ("purchase", "storage", "freight", "cost")
        ]
        lines.append("| " + " | ".join([NAMES[arm], *rates, *cost]) + " |")
    return lines


def timing(tables):
    runs = tables["trials"]
    base = take(runs, arm="scratch")
    lines = [
        "## How soon can an agent run 30 warehouses?",
        "",
        "One independent policy at a time on an RTX 5090. These are means across 16 matched seeds. Times include the validation checks until the first pass. Training continued afterward so we could compare the same budgets. All methods have the same stock formulas and observations. Scratch has no trained weights.",
        "",
        "| Start | Passed | New seconds | New speed vs scratch | New updates | Fewer | New network-days |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in d.ARM:
        r = take(runs, arm=arm)
        lines.append(
            f"| {NAMES[arm]} | {sum(x['pass'] for x in r)}/{len(r)} | {avg(r, 'seconds'):.5f} | {avg(base, 'seconds') / avg(r, 'seconds'):.2f}× | {avg(r, 'updates'):.2f} | {avg(base, 'updates') - avg(r, 'updates'):.2f} | {avg(r, 'new_days'):,.0f} |"
        )
    lines += [
        "",
        "| Start | Prior seconds | Prior updates | Total seconds | Total speed vs scratch | Total updates | Updates saved | Total network-days |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in d.ARM:
        r = take(runs, arm=arm)
        lines.append(
            f"| {NAMES[arm]} | {avg(r, 'prior_s'):.5f} | {avg(r, 'prior_updates'):.0f} | {avg(r, 'total_seconds'):.5f} | {avg(base, 'seconds') / avg(r, 'total_seconds'):.2f}× | {avg(r, 'total_updates'):.2f} | {avg(base, 'updates') - avg(r, 'total_updates'):.2f} | {avg(r, 'total_days'):,.0f} |"
        )
    lines += [
        "",
        "| Start | Updates to service alone | New training only (s) | Including lesson, no checks (s) | Through update 128 with checks (s), excluding lesson |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in d.ARM:
        r = take(runs, arm=arm)
        lines.append(
            f"| {NAMES[arm]} | {avg(r, 'service_updates'):.2f} | {avg(r, 'train_s'):.5f} | {avg(r, 'train_including_lesson'):.5f} | {avg(r, 'cap_seconds'):.5f} |"
        )
    lines += [
        "",
        "### Paired differences from scratch",
        "",
        "The prespecified comparison uses the mixed lesson. Negative differences mean less work. Intervals use 20,000 paired bootstrap samples of the training seeds. The same panels serve every method, so these intervals do not measure variation across a new business generator or hardware.",
        "",
        "| Mixed minus scratch | Mean | 95% interval | Pairs using less |",
        "|---|---:|---:|---:|",
    ]
    for k, label in [
        ("updates", "New updates"),
        ("seconds", "New time (s)"),
        ("total_updates", "Total updates"),
        ("total_seconds", "Total time (s)"),
        ("train_including_lesson", "Training without checks, including lesson (s)"),
    ]:
        x = take(
            tables["differences"],
            stage="training",
            arm="mixed",
            reference="scratch",
            metric=k,
        )[0]
        fmt = ".2f" if "updates" in k else ".5f"
        lines.append(
            f"| {label} | {x['difference']:{fmt}} | [{x['low']:{fmt}}, {x['high']:{fmt}}] | {x['lower']}/{len(d.SEEDS)} |"
        )
    return lines


def report(root, tables):
    setup = a.read(root / "setup.json")
    meta = a.read(root / "rules.json")
    with np.load(root / "rules.npz") as z:
        limit = a.pooled(z["panels"][meta["chosen"]["standard"]])["cost"]
        count = len(z["grid"])
    scores = tables["scores"]
    p = setup["params"]
    content = [
        "# Inventory transfer results",
        "",
        "![Training time and individual service coverage](comparison.svg)",
        "",
        *timing(tables),
        "",
        f"Each update samples {d.BATCH} businesses for {d.DAYS} days. A network-day includes all locations and three products. One model uses {p:,} FP32 parameters ({4 * p:,} bytes). The 30-warehouse compilation and first training block took {setup['first_calls_s']['first_train_30']:.2f} s with the existing JAX cache. Setup, scenario generation for evaluation, test scoring, serialization and compilation are excluded from warm times. Training includes its own simulation draws. Calibrating {count:,} rule settings on the validation networks took {meta['time_s']:.2f} s once, shared across comparisons.",
        "",
        "## Customer service and expense on 2,048 unseen networks",
        "",
        f"Pass at the first check with 99% of units filled and 98% of requested units on time on **each** validation panel, plus pooled expense at or below {limit:.5f} per unit delivered. The conventional base-stock rule set that validation ceiling. Test outcomes played no role in choosing checkpoints.",
        "",
        "Short lines are nonempty daily customer-product requests missing any quantity. Businesses passing is the proportion of networks individually clearing both service floors, irrespective of cost. One business has one simulated trajectory. Fill and on-time rates pool units within each seed. Expense is in synthetic currency per delivered unit, including purchases, storage and both transport legs. The training penalties are excluded.",
        "",
        "### First combined pass and conventional rules",
        "",
        *cost_table(take(scores, stage="stop"), METHODS),
        "",
        "The backup-aware benchmark is the lowest-cost qualifying setting on the validation grid with an extra adjustment for the service capability of alternative warehouses. A validation pass can miss the floors on a new sample.",
        "",
    ]
    for stage, title in [
        ("zero", "Before 30-warehouse practice"),
        ("equal", "128 updates including the lesson"),
        ("end", "128 updates on the new task alone"),
        ("best", "Lowest validation cost among service passes"),
    ]:
        content += [
            f"### {title}",
            "",
            *cost_table(take(scores, stage=stage), d.ARM),
            "",
        ]
    content += [
        "## Did the small-network skill survive?",
        "",
        "Retest the same 512 independent earlier-size businesses before and after 128 updates on the large networks. No rehearsal or distillation is involved.",
        "",
        "| Earlier lesson | Check | Fill | On time | Expense |",
        "|---|---|---:|---:|---:|",
    ]
    for arm, size in d.ARM.items():
        if size:
            for phase in ("zero", "end"):
                rows = take(tables["retention"], arm=arm, lesson_size=size, stage=phase)
                label = "Before" if phase == "zero" else "After"
                content.append(
                    f"| {NAMES[arm]} | {label} | {avg(rows, 'fill'):.3%} | {avg(rows, 'on_time'):.3%} | {avg(rows, 'cost'):.4f} |"
                )
    content += [
        "",
        "## Exploratory comparison across businesses",
        "",
        "Choose the qualifying checkpoint or rule covering the most individual validation businesses at a specified spending limit. Test those choices on **2,048 additional networks**. The larger budgets apply on validation only. These results use all 128 target updates for selection, so the first-pass training times above do not buy this extra search.",
        "",
    ]
    for b in a.BUDGETS:
        content += [
            f"### {b:.0%} of the conventional validation cost",
            "",
            *cost_table(take(tables["service"], budget=b), METHODS, "Policy"),
            "",
        ]
    content += [
        "[Plan](PLAN.md) · [Service follow-up](SERVICE.md) · [Run guide](REPRODUCE.md) · [Trials](trials.csv) · [Learning curves](curve.csv) · [Test outcomes](scores.csv) · [Service](service.csv) · [Retention](retention.csv) · [Paired comparisons](differences.csv)",
        "",
    ]
    return "\n".join(content)


def main(root, out):
    out.mkdir(parents=True, exist_ok=True)
    tables = load(root)
    tables["differences"] = list(differences(tables))
    for name, rows in tables.items():
        with (out / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        k: f"{v:.10f}" if isinstance(v, float) else v
                        for k, v in row.items()
                    }
                )
    (out / "REPORT.md").write_text(report(root, tables))
    (out / "comparison.svg").write_text(viewer.chart(tables))
    (out / "explorer.html").write_text(viewer.explorer(tables))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    main(args.root, args.out)
