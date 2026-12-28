"""Summarize the paired acquisition and retention measurements by order and task."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from relay_report import interval

LABELS = {
    "scratch": "Separate from scratch",
    "latest": "Keep fine-tuning",
    "library": "Family library",
    "rank4": "Rank-4 library",
    "sleep": "One replayed actor",
    "probe": "Try every policy",
    "restart": "Library + restart",
    "rank4_restart": "Rank 4 + restart",
}
FAMILIES = ("Inventory", "Corridor", "Dispatch", "Stopping", "Logic gates")


def read(root):
    config = json.loads((root / "config.json").read_text())
    scores = []
    history = []
    for seed in config["seeds"]:
        with np.load(root / f"sequence-{seed}.npz") as z:
            order = z["order"]
            for a in (order, order.T):
                assert np.all(np.sort(a, axis=1) == np.arange(10))
            assert (z["scores"][..., 0] == order).all()
            scores.append(z["scores"])
            history.append(z["history"])
    # Each independent block has ten rotations. Group them before resampling.
    data = np.stack(scores, axis=1)
    hist = np.stack(history, axis=1)
    assert np.all(np.isfinite(data))
    output = {}
    for m, d, h in zip(config["methods"], data, hist, strict=True):
        x = dict(zip(config["columns"], np.moveaxis(d, -1, 0), strict=True))
        x["actions"] = x["updates"] * config["steps"] + x["probes"]
        x["ms"] = 1000 * (x["lookup_s"] + x["train_s"] + x["store_s"])
        x["passed"] = x["before_storage"] >= config["target"]
        x["retention"] = (h[:, :, -1, :] >= config["target"]).mean(-1)
        x["final"] = h[:, :, -1, :].mean(-1)
        x["after"] = np.take_along_axis(h, x["task"].astype(int)[..., None], -1)[..., 0]
        output[m] = x
    # Scratch must be exactly invariant to order in each matched seed.
    a = output["scratch"]["actions"].mean(1)
    assert np.all(a == a[:, :1])
    with (root / "scores.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "method",
                "seed",
                "rotation",
                "position",
                *config["columns"],
                "actions",
                "ms",
                "passed",
                "after",
                "retention_at_end",
            ]
        )
        for m, d in output.items():
            for i, j, k in np.ndindex(d["actions"].shape):
                w.writerow(
                    [
                        m,
                        config["seeds"][i],
                        j,
                        k + 1,
                        *[
                            d[name][i, j, k]
                            for name in [
                                *config["columns"],
                                "actions",
                                "ms",
                                "passed",
                                "after",
                            ]
                        ],
                        d["retention"][i, j],
                    ]
                )
    return config, output


def tables(group):
    lines = [
        "| Method | Actions at 2 | Actions at 10 | Saved at 10 vs 2, 95% interval | Saved at 10 vs scratch, 95% interval | ms at 2 | ms at 10 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    ref = group["scratch"]["actions"].mean(1)
    for name, d in group.items():
        act = d["actions"].mean(1)
        ms = d["ms"].mean((0, 1))
        lines.append(
            f"| {LABELS[name]} | {act[:, 1].mean():,.0f} | {act[:, -1].mean():,.0f} | {interval(act[:, 1] - act[:, -1])} | {interval(ref[:, -1] - act[:, -1])} | {ms[1]:.1f} | {ms[-1]:.1f} |"
        )
    lines += [
        "",
        "| Method | All ten actions | PPO updates | Sleep updates | Seconds | Qualified when trained | Still qualified at end | Mean final score | Bytes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, d in group.items():
        lines.append(
            f"| {LABELS[name]} | {10 * d['actions'].mean():,.0f} | {10 * d['updates'].mean():.2f} | {576 if name == 'sleep' else 0} | {d['ms'].mean() / 100:.3f} | {d['passed'].mean():.2%} | {d['retention'].mean():.2%} | {d['final'].mean():.2%} | {d['bytes'][0, 0, -1]:,.0f} |"
        )
    lines += [
        "",
        "Only the second member of each family appears below. These paired comparisons use identical task positions for each baseline. Parentheses show the fraction reaching the target before storage.",
        "",
        "| Problem | " + " | ".join(LABELS[m] for m in group) + " |",
        "|---|" + "---:|" * len(group),
    ]
    for i, f in enumerate(FAMILIES):
        cells = []
        for d in group.values():
            active = (d["task"] // 2 == i) & (d["partner_seen"] == 1)
            cells.append(
                f"{d['actions'][active].mean():,.0f} ({d['passed'][active].mean():.0%})"
            )
        lines.append(f"| {f} | " + " | ".join(cells) + " |")
    return lines


def chart(root, primary, replica):
    ink = "#172f43"
    muted = "#466173"
    with plt.rc_context(
        {
            "font.size": 10,
            "text.color": ink,
            "xtick.color": muted,
            "ytick.color": muted,
            "axes.spines.top": False,
            "axes.spines.bottom": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.titlecolor": ink,
            "axes.labelcolor": muted,
        }
    ):
        fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.3))
        fig.subplots_adjust(left=0.08, right=0.97, top=0.725, bottom=0.23, wspace=0.23)
        fig.text(
            0.075,
            0.90,
            "Is task ten easier to learn than task two?",
            fontsize=21,
            weight="bold",
        )
        fig.text(
            0.075,
            0.835,
            "Ten tasks in five families   /   12 seeds per experiment   /   Every task appears at every position",
            color=muted,
            size=11,
        )
        for ax, group, keys, title in zip(
            axes,
            (primary, replica),
            (
                ("scratch", "library", "sleep", "latest"),
                ("scratch", "library", "restart", "rank4_restart"),
            ),
            ("Original study", "Four-update restart on new seeds"),
            strict=True,
        ):
            ax.set_title(title, loc="left", weight="bold", pad=14, fontsize=13)
            for m, col in zip(
                keys, (ink, "#b94e24", "#007c73", "#8553aa"), strict=True
            ):
                curve = group[m]["actions"].mean((0, 1))
                ax.plot(
                    np.arange(1, 11),
                    curve / 1000,
                    lw=2.3,
                    color=col,
                    label=LABELS[m],
                    marker="o",
                    ms=4,
                    linestyle="--" if m == "scratch" else "-",
                )
            ax.set_xticks(range(1, 11))
            ax.set_xlim(0.8, 10.2)
            ax.set_ylim(bottom=0)
            ax.set_xlabel("Task position")
            ax.grid(axis="y", color="#e7edef")
            ax.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.17),
                ncol=2,
                frameon=False,
                fontsize=9,
            )
        axes[0].set_ylabel("Mean interactions (thousands)")
        fig.text(
            0.08,
            0.025,
            "Lower is cheaper. Misses count at the cap. Panels have different vertical scales. Offline replay takes additional time.",
            color=muted,
            fontsize=9,
        )
        fig.savefig(root / "comparison.png", dpi=165)
        plt.close(fig)


def report(root):
    cfg, first = read(root)
    more, follow = read(root / "restart")
    assert not set(cfg["seeds"]) & set(more["seeds"])
    chart(root, first, follow)
    lines = [
        "# Learning across ten problems",
        "",
        "[Design](DESIGN.md) · [First experiment](scores.csv) · [New seeds with restarts](restart/scores.csv)",
        "",
        "![Actions needed at each task position](comparison.png)",
        "",
        "Every position averages the same ten tasks. One PPO update uses 512 simulator actions. An agent stops as soon as its expected return covers 90% of the gap between uniform random play and optimal play. Runs that miss count at the 24,576-action cap plus any selection trials. Positive savings favor task ten. The intervals resample 12 independent seed blocks in pairs 20,000 times, with all ten rotations kept together.",
        "",
        "## First experiment",
        "",
        *tables(first),
        "",
        "## Fresh seeds, with a limit on reuse",
        "",
        "After seeing failures on the logic gates, we added one rule. If the retrieved partner misses the target after four PPO updates, discard it and start fresh within the same 48-update budget. The rule applies to all five families. This follow-up uses different seeds for the same task definitions. Compare methods within a table.",
        "",
        *tables(follow),
        "",
        "## Reading the numbers",
        "",
        "The clock includes lookup, PPO, stopping checks, storage and any sleep. It excludes construction of the task tables, shared random streams and the separate retention audit. CPU workers ran concurrently. The primary cost is sampled interactions, with offline updates reported separately. The reported bytes are resident float32 policy weights and patches for all ten tasks, including a shared base when needed.",
        "",
        "Qualification is measured immediately after training. Retention measures all ten policies at the end, with compression or sleep applied. The mean score uses the same random-to-optimal normalization, and can fall below zero. Known family membership is supplied. A later task is more likely to have a matching predecessor. This design does not test discovery of families or transfer to an eleventh unseen family.",
        "",
    ]
    (root / "REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
