"""Rebuild the offline memory report and plot from saved measurements."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

INK, TEAL, BLUE, RED, GRAY, GRID = (
    "#132F45",
    "#00755B",
    "#345AA4",
    "#B34729",
    "#536C7D",
    "#DFE8EF",
)

NAMES = {
    "before": "Original network",
    "cache_only": "Original + learned recall",
    "uniform": "Uniform replay",
    "popular": "Uniform + frequent",
    "surprise": "Uniform + cost per visit",
    "uniform_cost": "Uniform + total cost",
    "cost": "Cost-weighted replay + total cost",
    "vote": "Location votes + total cost",
    "forecast_only": "Learned replay",
    "forecast_frequency": "Learned replay + frequent",
    "forecast_cost": "Learned replay + total cost",
    "adaptive": "Learned replay + learned recall",
    "all_sites": "Original + all locations",
    "forecast_all": "Learned replay + all locations",
}


def bounds(x):
    # Resample whole units. A column contains all the measurements in a pair.
    rng = np.random.default_rng(520142)
    boot = rng.integers(0, len(x), size=(10000, len(x)))
    return np.quantile(x[boot].mean(1), [0.025, 0.975], axis=0)


def diff(x):
    lo, hi = bounds(x)
    return f"{x.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"


def by_order_group(x):
    # The original study counterbalances the initial task in consecutive fours.
    return x.reshape(len(x) // 4, 4, *x.shape[1:]).mean(1) if len(x) % 4 == 0 else x


def plot(path, steps, logic, budgets, storage, all_locations):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.bottom": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.labelcolor": GRAY,
            "xtick.color": GRAY,
            "ytick.color": GRAY,
        }
    )
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.5, 5.7))
    fig.subplots_adjust(left=0.075, right=0.967, top=0.68, bottom=0.205, wspace=0.26)
    fig.text(
        0.075,
        0.91,
        "What stays in the network and what needs a memory?",
        size=20,
        weight="bold",
    )
    fig.text(
        0.075,
        0.848,
        "Two offline experiments    /    Shading shows 95% bootstrap intervals",
        size=11,
        color=GRAY,
    )
    for axis, title, caption in (
        (
            ax,
            "Logic with external memory disabled",
            f"Four-choice accuracy   ·   {len(logic)} agents   ·   Higher is better",
        ),
        (
            bx,
            "How much exact recall helps",
            f"Cost per 1,000 decisions   ·   {len(storage)} worlds   ·   Lower is better",
        ),
    ):
        axis.text(0, 1.17, title, transform=axis.transAxes, weight="bold", size=13)
        axis.text(0, 1.072, caption, transform=axis.transAxes, color=GRAY)
        axis.grid(axis="y", color=GRID)
        axis.tick_params(length=0, pad=8)
        axis.set_axisbelow(True)

    def curve(axis, labels, values, units, color, xlabel):
        x = np.log2(np.array(labels) + 1)
        low, high = bounds(units)
        axis.fill_between(x, low, high, color=color, alpha=0.16, lw=0)
        axis.plot(
            x,
            values.mean(0),
            lw=2.6,
            marker="o",
            ms=6,
            mec="white",
            mew=0.9,
            color=color,
        )
        axis.set_xticks(x, labels)
        axis.set_xlabel(xlabel, labelpad=12)
        axis.set_xlim(-0.12, x[-1] + 0.28)
        return x, values.mean(0)

    x, y = curve(ax, steps, logic, by_order_group(logic), TEAL, "Offline updates")
    ax.set(ylim=(0.60, 1), yticks=np.arange(0.6, 1.01, 0.1))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for i, offset in [(0, (9, -6)), (2, (0, -20)), (-1, (-10, 11))]:
        ax.annotate(
            f"{y[i]:.1%}",
            (x[i], y[i]),
            xytext=offset,
            textcoords="offset points",
            color=TEAL,
            weight="bold",
            ha="left" if i == 0 else "center",
        )
    x, y = curve(bx, budgets, storage, storage, BLUE, "Maximum exact memories")
    bx.set(ylim=(0, 605), yticks=[0, 100, 200, 300, 400, 500, 600])
    bx.axhline(all_locations, lw=1.5, ls="--", color=RED)
    bx.text(
        x[-1],
        all_locations + 55,
        f"Cost rule for every location   {all_locations:.0f}",
        ha="right",
        color=RED,
    )
    for i, offset in [(0, (10, 3)), (4, (0, 15)), (-1, (-6, -20))]:
        bx.annotate(
            f"{y[i]:.0f}",
            (x[i], y[i]),
            xytext=offset,
            textcoords="offset points",
            color=BLUE,
            weight="bold",
            ha="left" if i == 0 else "center",
        )
    fig.text(
        0.075,
        0.048,
        "Both horizontal axes use log₂(1 + count). The warehouse comparison holds the neural policy fixed and varies exact recall.",
        color=GRAY,
        size=10,
    )
    fig.savefig(path, dpi=165, facecolor="white")
    plt.close(fig)


def report(path):
    a = dict(np.load(path / "logic.npz"))
    b = dict(np.load(path / "warehouse.npz"))
    c = dict(np.load(path / "capacity.npz"))
    cfg = json.loads((path / "warehouse.json").read_text())
    names = cfg["methods"]
    cap = cfg["capacity"]
    half = len(a["teacher"]) // 2
    j = list(a["methods"]).index("balanced")
    acc = a["accuracy"][:, :, half:].astype(float)
    balanced = acc[:, j]
    overall = balanced.mean(2).T
    truth = np.array([[0, 0, 0, 1], [0, 1, 1, 1], [0, 1, 1, 0], [1, 1, 0, 1]], bool)
    correct = ((a["outputs"][:, j, half:] > 0.5) == truth).all((2, 3)).sum(1)
    teacher = a["teacher"][half:].astype(float).mean(1)

    def per(label, metric="cost"):
        return np.nanmean(b[metric][:, names.index(label)].astype(float), axis=0)

    adaptive = per("adaptive")
    all_sites = per("forecast_all")
    budgets = [0, *c["budgets"].tolist()]
    costs = np.column_stack((per("forecast_only"), c["cost"].mean(0).T))
    lines = [
        "# Measured results for offline consolidation",
        "",
        "[Experiment design and reproduction](DESIGN.md) · [Run configuration](warehouse.json)",
        "",
        "![Neural performance and the value of exact recall](sleep.png)",
        "",
        "## Do the controllers still work without a memory read?",
        "",
        f"These scores use the {len(overall)} confirmation agents from the earlier study. Each sees 256 fresh menus per operation. A controller must pick the one correct option among four. Its neural reader can still misread an individual clause even when the controller combines the two predictions correctly.",
        "",
        "| Balanced updates | AND | OR | XOR | Implication | Mean | Agents correct on all 16 internal cases |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for step, ar, nt in zip(a["checks"], balanced, correct, strict=True):
        lines.append(
            f"| {step} | "
            + " | ".join(f"{v:.2%}" for v in ar.mean(0))
            + f" | {ar.mean():.2%} | {nt}/{len(overall)} |"
        )
    lines += [
        "",
        f"Balanced replay gained **{diff(by_order_group(100 * (overall[:, -1] - overall[:, 0])))} percentage points** over the unchanged controller. With the same neural reader, the table scored {teacher.mean():.2%}. Across {len(teacher) * 1024:,} questions the network answered {round(overall[:, -1].sum() * 1024):,} correctly and the table answered {round(teacher.sum() * 1024):,} correctly.",
        "",
        "| Replay schedule | " + " | ".join(f"{v} updates" for v in a["checks"]) + " |",
        "|---|" + "---:|" * len(a["checks"]),
    ]
    for i, label in enumerate(
        (
            "Proportional to visits",
            "All entries equally",
            "Proportional to disagreement",
        )
    ):
        lines.append(
            "| "
            + label
            + " | "
            + " | ".join(f"{v:.2%}" for v in acc[:, i].mean((1, 2)))
            + " |"
        )
    lines += [
        "",
        "## What helps the next day?",
        "",
        f"The {cfg['seeds']} evaluation worlds used identical events across methods. Entries show six-night means. The first column of numbers is cost per 1,000 visits, lower is better. The next four are hit rates. A new location can have a familiar pattern. The withheld pattern is a separate test on a warning combination absent from every training day. False alarms are the share of clear visits that prompted a pause.",
        "",
        "| Policy | Cost | Routine | Warning at new location | Withheld warning | Local exception | False alarms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in names:
        metrics = ["ordinary", "novel_warning", "withheld_warning", "local", "false"]
        lines.append(
            f"| {NAMES[name]} | {per(name).mean():.2f} | "
            + " | ".join(f"{per(name, k).mean():.2%}" for k in metrics)
            + " |"
        )
    lines += [
        "",
        f"With a limit of {cap}, learned recall kept {per('adaptive', 'kept').mean():.2f} entries on average. {per('adaptive', 'special_kept').mean():.2f} were persistent local exceptions. {per('adaptive', 'one_off_kept').mean():.2f} were ordinary locations with a transient incident that day. The saved exceptions affected {per('adaptive', 'overrides').mean():.2%} of future decisions. The false alarm rate on the separately withheld quiet patterns was {per('adaptive', 'withheld_false').mean():.2%}.",
        "",
        "### Cost saved by learned replay with learned recall",
        "",
        f"Positive numbers favor the learned pair with {cap} slots. The comparison with total cost measures a simple heuristic on the same replayed network. Costs for all locations use a different decision rule as well as more storage.",
        "",
        "| Comparator | Cost saved per 1,000 visits and paired 95% interval |",
        "|---|---:|",
    ]
    for name in names:
        if name != "adaptive":
            lines.append(f"| {NAMES[name]} | {diff(per(name) - adaptive)} |")
    lines += [
        "",
        "## Exploratory storage comparison",
        "",
        "The neural policy stays fixed across budgets at each night. Every budget gets its own evolving set of exceptions. A positive difference in the last column favors selective recall over applying a cumulative cost rule to every location.",
        "",
        "| Capacity | Entries used | True local exceptions kept | Cost | Cost saved vs all locations and paired 95% interval |",
        "|---:|---:|---:|---:|---:|",
    ]
    for i, k in enumerate(budgets):
        val = costs[:, i]
        kept, local = (c[key][:, i - 1].mean() if i else 0 for key in ("kept", "local"))
        lines.append(
            f"| {k} | {kept:.2f} | {local:.2f} | {val.mean():.2f} | {diff(all_sites - val)} |"
        )
    lines += [
        "",
        f"The cumulative rule received {per('forecast_all', 'observed').mean():,.1f} distinct locations on average and {b['observed'][-1, 0].mean():,.1f} by night six. At capacity {budgets[-1]}, the learned policy used at most {c['kept'][:, -1].max()} entries in any world on any night. Extra capacity helped until the curve flattened.",
        "",
        "## How to read the uncertainty",
        "",
        "Intervals are percentile bootstraps with 10,000 paired draws. The logic comparison resamples counterbalanced groups of four agents. Warehouse comparisons first average the six days within each world, then resample entire worlds. A single pair of trained memory managers is shared by all evaluation worlds. Intervals condition on those managers and the chosen environments. They do not cover variation from retraining the managers, choosing other task families, or comparing many methods. The storage sweep followed the initial eight-slot study.",
        "",
        f"The warehouse run took {cfg['seconds']:.1f} s on the {cfg['hardware']}, including {cfg['fit_seconds']:.1f} s to prepare development examples and fit both managers. The three logic replay schedules ran together in {float(a['seconds']):.1f} s. These are local training timings and exclude the later CPU verification and plots.",
    ]
    (path / "REPORT.md").write_text("\n".join(lines) + "\n")
    plot(path / "sleep.png", a["checks"], overall, budgets, costs, all_sites.mean())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    report(p.parse_args().path)
