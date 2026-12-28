"""Paired time-to-threshold and return comparisons for LunarLander-v3."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    return json.loads(path.read_text())


def paired(x):
    rng = np.random.default_rng(90721)
    indices = rng.integers(len(x), size=(20000, len(x)))
    lo, hi = np.quantile(x[indices].mean(1), (0.025, 0.975))
    return f"{x.mean():+,.1f} [{lo:+,.1f}, {hi:+,.1f}]"


def crossing(y):
    both = (y[:, 1:] >= 200) & (y[:, :-1] >= 200)
    return np.where(both.any(1), both.argmax(1) + 1, len(y[0]) - 1), both.any(1)


def collect(root, arm):
    run = read(root / arm / "run.json")
    samples = []
    for s in run["seeds"]:
        with np.load(root / arm / f"{arm}-{s}" / "scores.npz") as z:
            samples.append(dict(z))
    r = {k: np.stack([d[k] for d in samples]) for k in samples[0]}
    r["score"] = r["eval"][:, :, :, 0].mean(2)
    r["time"], r["reached"] = crossing(r["score"])
    r["moves"] = r["time"] * run["stride"]
    r["total"] = r["moves"] + (run["prerequisites"] if arm == "skills" else 0)
    r["wall"] = r["seconds"][np.arange(len(samples)), r["time"]]
    return run, r


def chart(root, cfg, a, b):
    ink = "#142e39"
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.spines.bottom": False,
            "text.color": ink,
            "xtick.color": "#46646b",
            "ytick.color": "#46646b",
            "font.size": 10,
            "legend.frameon": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.8), sharey=True)
    fig.subplots_adjust(top=0.71, left=0.074, bottom=0.20, wspace=0.13, right=0.97)
    fig.text(
        0.073,
        0.90,
        "Does practice make LunarLander faster to learn?",
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.073,
        0.835,
        f"Mean return on 16 evaluation episodes   /   {len(cfg['seeds'])} paired training seeds   /   Shading shows one standard error",
        fontsize=11,
        color="#46646b",
    )
    for i, ax in enumerate(axes):
        ax.set_title(
            ["Steps in LunarLander", "All training steps, including lessons"][i],
            loc="left",
            fontsize=13,
            weight="bold",
            pad=10,
        )
        ax.grid(axis="y", color="#e0e6e7", lw=0.8)
        ax.axhline(200, ls="--", lw=1.4, color="#829396")
        ax.tick_params(length=0, pad=6)
        for r, color, name in (
            (a, "#3c5195", "Scratch PPO"),
            (b, "#007960", "Two specialists + PPO"),
        ):
            k = r["score"]
            offset = cfg["prerequisites"] if i and r is b else 0
            x = (cfg["stride"] * np.arange(k.shape[1]) + offset) / 1000
            avg = k.mean(0)
            band = k.std(0, ddof=1) / np.sqrt(len(k))
            ax.fill_between(x, avg - band, avg + band, color=color, alpha=0.12, lw=0)
            ax.plot(x, avg, color=color, lw=2.35, label=name, marker="o", ms=3.7)
        ax.legend(loc="lower right")
        ax.set_xlabel("Training steps (thousands)", labelpad=10)
        ax.set_xlim(-6, 600)
        ax.set_ylim(min(-450, min(s["score"].mean(0).min() for s in (a, b)) - 70), 315)
    fig.text(
        0.073,
        0.043,
        "The curriculum uses 49,152 steering steps and 49,152 throttle steps. The dashed line marks a mean score of 200.",
        fontsize=10,
        color="#46646b",
    )
    fig.savefig(root / "comparison.png", dpi=155)
    plt.close(fig)


def report(root):
    cfg, a = collect(root, "scratch")
    second, b = collect(root, "skills")
    for key in (
        "seeds",
        "budget",
        "stride",
        "prerequisites",
        "eval_seeds",
        "final_seeds",
    ):
        assert cfg[key] == second[key]
    assert set(cfg["eval_seeds"]).isdisjoint(cfg["final_seeds"])
    chart(root, cfg, a, b)
    with np.load(root / "handoff.npz") as handoff:
        np.testing.assert_array_equal(handoff["seeds"], cfg["seeds"])
        before = handoff["data"].mean(1)
    final_a, final_b = (r["final"][:, :, 0].mean(1) for r in [a, b])
    full = b["score"].shape[1]
    sidx, smask = crossing(a["score"][:, :full])
    old = sidx * cfg["stride"]
    llm = read(Path(__file__).resolve().parent.parent / "lander/curriculum.json")[
        "invocation"
    ]
    lines = [
        "# Did the lessons pay for themselves?",
        "",
        "![Full-task versus total training curves](comparison.png)",
        "",
        "The table counts the second of two consecutive evaluations with a mean score of at least 200. Each check uses the same 16 evaluation starts and greedy actions. The final evaluation uses 100 separate starts per agent after the full equal budget. A run missing the threshold counts at the cap.",
        "",
        "| Metric | Scratch PPO | Two specialists + PPO | Paired difference and 95% interval |",
        "|---|---:|---:|---:|",
    ]

    def row(label, x, y):
        lines.append(
            f"| {label} | {x.mean():,.1f} | {y.mean():,.1f} | {paired(x - y)} |"
        )

    row("Full-task steps to threshold, common cap", old, b["moves"])
    row("All training steps to threshold", a["total"], b["total"])
    row("Training seconds to threshold", a["wall"], b["wall"])
    row("Return before full training", a["score"][:, 0], b["score"][:, 0])
    row("Return after 98,304 total training steps", a["score"][:, 3], b["score"][:, 0])
    row("Return after 98,304 full-task steps", a["score"][:, 3], b["score"][:, 3])
    row("Final score after equal total training", final_a, final_b)
    row(
        "Final positive landings (%)",
        100 * a["final"][:, :, 2].mean(1),
        100 * b["final"][:, :, 2].mean(1),
    )
    lines += [
        "",
        "Differences are scratch minus curriculum. Positive step or time differences favor the curriculum. Negative return differences favor the curriculum. Intervals use 20,000 paired bootstrap resamples of training seeds, conditional on the same set of test starts. They exclude variability from redesigning the lessons.",
        "",
        f"Before any full-task updates, the saved combinations averaged {before[:, 0].mean():.1f} points on a separate 100-start check, with {100 * before[:, 2].mean():.1f}% positive landings. {(before[:, 0] >= 200).sum()} of {len(before)} combinations averaged at least 200. These extra episodes used another set of starts after the strong initial results were observed.",
        "",
        f"The common full-task cap is {(full - 1) * cfg['stride']:,} steps. At that point {smask.sum()}/{len(old)} scratch policies and {b['reached'].sum()}/{len(old)} curriculum policies had qualified. At the full budget of {cfg['budget']:,} total steps {a['reached'].sum()}/{len(old)} scratch policies had qualified.",
        "",
        f"The change in full-task steps was {100 * (b['moves'].mean() / old.mean() - 1):+.1f}% on average. Counting the lessons, the paired mean saving was {a['total'].mean() - b['total'].mean():+,.0f} steps ({100 * (1 - b['total'].mean() / a['total'].mean()):+.1f}%). Across the pairs, the curriculum finished earlier in {(a['total'] > b['total']).sum()}, later in {(a['total'] < b['total']).sum()} and at the same checkpoint in {(a['total'] == b['total']).sum()}.",
        "",
        f"Specialist training and combination took {b['prior'].mean():.1f} seconds per run on average. The one-time Astra call took {llm['seconds']:.1f} s and is separate. Logged training times exclude evaluation, process startup and simulator construction. The two cohorts ran in separate batches of {cfg['workers']} CPU workers. Whole batches including evaluations took {cfg['seconds']:.1f} s for scratch and {second['seconds']:.1f} s for the curriculum.",
        "",
        "## Paired measurements",
        "",
        "| Seed | Scratch total | Specialist full task | Specialist total | Combined before training | Scratch final | Specialist final |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, seed in enumerate(cfg["seeds"]):
        lines.append(
            f"| {seed} | {a['total'][i]:,} | {b['moves'][i]:,} | {b['total'][i]:,} | {before[i, 0]:.1f} | {final_a[i]:.1f} | {final_b[i]:.1f} |"
        )
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")
    with (root / "curves.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "arm",
                "seed",
                "target_steps",
                "total_steps",
                "mean_return",
                "positive_landing_rate",
                "training_seconds",
            ]
        )
        for name, arm, prior in (
            ("scratch", a, 0),
            ("skills", b, cfg["prerequisites"]),
        ):
            for i, s in enumerate(cfg["seeds"]):
                for j, score in enumerate(arm["score"][i]):
                    writer.writerow(
                        [
                            name,
                            s,
                            j * cfg["stride"],
                            j * cfg["stride"] + prior,
                            score,
                            arm["eval"][i, j, :, 2].mean(),
                            arm["seconds"][i, j],
                        ]
                    )
    print("\n".join(lines[:20]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
