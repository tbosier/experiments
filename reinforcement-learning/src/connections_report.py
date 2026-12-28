"""Summarize paired learning speed, matrix measurements and interventions."""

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
    "scratch": "Scratch",
    "full": "Tune everything",
    "cross": "Tune only cross-connections",
    "blocked": "Keep cross-connections at zero",
}
DIRECTIONS = ("Steering → throttle", "Throttle → steering")
CUTS = (
    "Before PPO",
    "Intact",
    "Cut steering → throttle",
    "Cut throttle → steering",
    "Cut both",
    "Rank 1 each",
    "Rank 4 each",
    "Rank 8 each",
)


def data(root, seeds, name, key):
    return np.stack([np.load(root / f"{name}-{s}.npz")[key] for s in seeds])


def chart(root, ranks, labels, land):
    ink = "#182d40"
    muted = "#4c6471"
    red = "#b54c27"
    teal = "#007972"
    with plt.rc_context(
        {
            "font.size": 10,
            "text.color": ink,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.spines.bottom": False,
            "xtick.color": muted,
            "ytick.color": muted,
            "axes.labelcolor": muted,
        }
    ):
        fig, (left, right) = plt.subplots(
            1, 2, figsize=(13.0, 6.2), gridspec_kw={"width_ratios": [1, 1.18]}
        )
        fig.subplots_adjust(top=0.73, bottom=0.21, left=0.067, right=0.95, wspace=0.67)
        fig.text(
            0.065,
            0.905,
            "Can a pilot learn by changing only the links between two skills?",
            weight="bold",
            size=18,
        )
        fig.text(
            0.065,
            0.842,
            "LunarLander-v3    /    12 training seeds    /    100 shared test starts per seed",
            color=muted,
            size=11,
        )
        left.set_title(
            "Cross-connections during full training",
            loc="left",
            size=12,
            pad=13,
            weight="bold",
        )
        for k, color in enumerate((teal, red)):
            a = ranks[:, :, k, 0]
            t = np.arange(a.shape[1])
            left.plot(t, a.mean(0), color=color, lw=2.6, label=DIRECTIONS[k])
            err = a.std(0, ddof=1) / np.sqrt(len(a))
            left.fill_between(
                t, a.mean(0) - err, a.mean(0) + err, color=color, alpha=0.12
            )
        left.set_ylim(bottom=0)
        left.set_xlim(0, 120)
        left.legend(frameon=False, loc="upper left")
        left.set_xlabel("PPO updates  ·  4,096 actions each", labelpad=9)
        left.set_ylabel("Frobenius norm", labelpad=5)
        left.grid(axis="y", color="#e2eaeb")
        right.set_title(
            "Successful landings", loc="left", size=12, pad=13, weight="bold"
        )
        y = np.arange(len(labels))
        for j, scores in enumerate(land):
            c = teal if j in (3, 4) else ink
            right.scatter(
                scores,
                y[j] + np.linspace(-0.11, 0.11, len(scores)),
                s=17,
                color=c,
                zorder=3,
                alpha=0.3,
                edgecolor="none",
            )
            right.scatter(
                scores.mean(),
                y[j],
                s=60,
                color=c,
                zorder=4,
                marker="D",
                edgecolor="white",
                linewidth=0.6,
            )
            right.text(
                103, y[j], f"{scores.mean():.2f}%", va="center", weight="bold", color=c
            )
        right.set_yticks(y, labels)
        right.invert_yaxis()
        right.set_xlim(min(0, np.min(land)), 116)
        right.set_xticks(np.arange(0, 101, 25))
        right.set_xlabel("Positive terminal outcome (%)", labelpad=9)
        right.grid(axis="x", color="#e2eaeb")
        right.tick_params(axis="y", length=0, pad=8)
        fig.text(
            0.067,
            0.048,
            "Shading shows one standard error. Dots are individual seeds and diamonds are means. The 512-byte update requires the saved base.",
            size=9.5,
            color=muted,
        )
        fig.savefig(root / "comparison.png", dpi=160)
        plt.close(fig)


def report(root):
    meta = json.loads((root / "training.json").read_text())
    seeds = meta["seeds"]
    probe = data(root, seeds, "probe", "scores").mean(2)
    extra = np.load(root / "extra.npz")
    compressed = extra["scores"].mean(2)
    timing = data(root, seeds, "clock", "timing")
    prep = data(root, seeds, "clock", "prep")
    arms = np.load(root / f"clock-{seeds[0]}.npz")["arms"].tolist()
    exact = int(data(root, seeds, "full", "exact").sum())
    matches = int(data(root, seeds, "clock", "exact").sum())
    ranks = {a: data(root, seeds, a, "ranks") for a in meta["arms"]}
    assert not ranks["blocked"].any()
    results = {"scratch": compressed[:, 0]}
    results.update({a: data(root, seeds, a, "final").mean(1) for a in meta["arms"]})
    drill = np.load(root / "retention.npz")
    means = drill["returns"].mean(-1)
    agreement = drill["agreement"] * 100
    land = lambda a: results[a][:, 2] * 100
    comparisons = [
        land("scratch"),
        probe[:, 0, 2] * 100,
        land("full"),
        land("cross"),
        compressed[:, 1, 2] * 100,
        land("blocked"),
        probe[:, 4, 2] * 100,
    ]
    chart(
        root,
        ranks["full"],
        [
            "Scratch",
            "Before PPO",
            "All weights",
            "Only links",
            "512-byte update",
            "Links held at zero",
            "Links cut after PPO",
        ],
        comparisons,
    )
    rows = [
        "# Learning through the connections",
        "",
        "[Method](DESIGN.md) · [Timing and final scores](scores.csv) · [Matrix history](matrices.csv) · [Interventions](probes.csv)",
        "",
        "![Connection strength through training and paired landing outcomes](comparison.png)",
        "",
        "## How much training did it take?",
        "",
        "Each row averages 12 separate single-pilot runs to the second consecutive check at 200 points. Each check uses the same 16 validation starts. Time includes rollouts and optimization. Total seconds include both lessons when used. The last column also counts the time spent checking scores.",
        "",
        "| Allowed actor changes | Qualified | Lesson steps | Lander steps | Total steps | PPO updates, lessons + lander | Lander seconds | Total seconds | With checks |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    records = []
    totals = {}
    for j, a in enumerate(arms):
        ticks, elapsed, wall, ok = timing[:, j].T
        pre, updates = (0, 0) if j == 0 else (98304, 48)
        pay = prep if j else np.zeros_like(prep)
        totals[a] = (ticks + pre, elapsed + pay)
        rows.append(
            f"| {LABELS[a]} | {int(ok.sum())}/12 | {pre:,} | {ticks.mean():,.0f} | {ticks.mean() + pre:,.0f} | {updates} + {ticks.mean() / 4096:.2f} | {elapsed.mean():.2f} | {(elapsed + pay).mean():.2f} | {(wall + pay).mean():.2f} |"
        )
        for i, s in enumerate(seeds):
            records.append(
                [
                    a,
                    s,
                    int(ok[i]),
                    pre,
                    int(ticks[i]),
                    int(pre + ticks[i]),
                    int(updates + ticks[i] / 4096),
                    pay[i],
                    elapsed[i],
                    elapsed[i] + pay[i],
                    wall[i] + pay[i],
                    *results[a][i],
                ]
            )
    rows += [
        "",
        f"Lesson time averaged {prep.mean():.2f} s. {matches}/12 repeated lesson pairs matched the published weights bit for bit. All three transfer conditions start at those published weights. Lesson PPO uses 128 optimizer steps per update and the full simulator uses 96. Unqualified runs count at the cap. The one-time 261.64 s planner call is separate.",
        "",
        "| Saving over scratch | Total steps, 95% interval | Total training seconds, 95% interval |",
        "|---|---:|---:|",
    ]
    for a in arms[1:]:
        rows.append(
            f"| {LABELS[a]} | {interval(totals['scratch'][0] - totals[a][0])} | {interval(totals['scratch'][1] - totals[a][1], 2)} |"
        )
    rows += [
        "",
        "## After the full budget",
        "",
        f"All trained pilots used 589,824 actions including lessons. Full tuning reproduced {exact}/12 archived pilots bit for bit. The tests use 100 fresh starts shared across methods and seeds. Scratch and post-training interventions use the published networks. Other training rows use the new runs.",
        "",
        "| Policy | Return | Landed | Difference from scratch in percentage points, 95% interval |",
        "|---|---:|---:|---:|",
    ]
    for title, z in [
        (LABELS["scratch"], results["scratch"]),
        ("Untuned combination", probe[:, 0]),
        *[(LABELS[a], results[a]) for a in arms[1:]],
    ]:
        rows.append(
            f"| {title} | {z[:, 0].mean():.2f} | {z[:, 2].mean():.2%} | {interval(100 * z[:, 2] - land('scratch'), 2)} |"
        )
    rows += [
        "",
        "## What developed between the specialists?",
        "",
        "The block names follow the original specialists. Training every weight can change the roles of these units. The first nonzero measurement occurs after one PPO update. The last three columns measure how many singular directions carry 90%, 95% and 99% of squared weight magnitude, averaged over seeds.",
        "",
        "| Training | Direction | Update | Norm | Stable rank | Entropy rank | Top share | k90 | k95 | k99 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in ("full", "cross"):
        for k, d in enumerate(DIRECTIONS):
            for t in (1, 8, 120):
                norm, sr, er, k90, k95, k99, top = ranks[a][:, t, k].mean(0)
                rows.append(
                    f"| {LABELS[a]} | {d} | {t} | {norm:.3f} | {sr:.2f} | {er:.2f} | {top:.1%} | {k90:.2f} | {k95:.2f} | {k99:.2f} |"
                )
    rows += [""]
    for a in ("full", "cross"):
        delta = ranks[a][:, -1, 1, 0] - ranks[a][:, -1, 0, 0]
        rows += [
            f"**{LABELS[a]}** had a larger throttle → steering norm in {(delta > 0).sum()}/12 runs. The mean difference was {interval(delta, 3)}.",
            "",
        ]
    rows += [
        "## Change the trained pilot, with no further learning",
        "",
        "Each intervention starts from the intact, fully tuned policy. The rank tests keep the largest singular directions of each off-diagonal block and leave every other weight untouched.",
        "",
        "| Intervention | Return | Landed | Difference from intact in points, 95% interval |",
        "|---|---:|---:|---:|",
    ]
    for i, title in enumerate(CUTS[1:], 1):
        z = probe[:, i]
        rows.append(
            f"| {title} | {z[:, 0].mean():.2f} | {z[:, 2].mean():.2%} | {interval(100 * (z[:, 2] - probe[:, 1, 2]), 2)} |"
        )
    rows += [
        "",
        "## Store only a change to the frozen specialists",
        "",
        "Here PPO learned only the two blocks. Compress them after training. Each rank adds four 32-element float32 vectors. Dropping the update restores every parameter at handoff. The original combined actor must be available. A dense deployment copy still uses 19,984 bytes.",
        "",
        "| Stored change | Extra bytes | Return | Landed | Difference from uncompressed in points, 95% interval |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, n, z in [
        ("Two dense 32 × 32 blocks", 8192, results["cross"]),
        ("Rank 1 per block", 512, compressed[:, 1]),
        ("Rank 4 per block", 2048, compressed[:, 2]),
    ]:
        rows.append(
            f"| {label} | {n:,} | {z[:, 0].mean():.2f} | {z[:, 2].mean():.2%} | {interval(100 * z[:, 2] - land('cross'), 2)} |"
        )
    rows += [
        "",
        "## Do the original lessons still work?",
        "",
        "Each policy ran 512 episodes of each source lesson per seed with the original sensor mask and action choices. Higher returns are better within a lesson. Agreement compares the greedy action to the handoff policy on states visited by the tested pilot.",
        "",
        "| Policy | Steering return | Steering agreement | Throttle return | Throttle agreement |",
        "|---|---:|---:|---:|---:|",
    ]
    for j, name in enumerate(
        (
            "Handoff",
            "Tune everything",
            "Tune only cross-connections",
            "Keep cross-connections at zero",
            "Tune everything then cut both",
        )
    ):
        r = means[:, j].mean(0)
        g = agreement[:, j].mean(0)
        rows.append(
            f"| {name} | {r[0]:+.3f} | {g[0]:.2f}% | {r[1]:+.3f} | {g[1]:.2f}% |"
        )
    with np.load(root / "pairs.npz") as pairs:
        np.testing.assert_array_equal(pairs["seeds"], seeds)
        grades = pairs["grades"]
        i, j = pairs["choice"]
        np.testing.assert_array_equal([i, j], grades.argmax(0))
        scores = pairs["scores"].mean(2)
    with (root / "pairs.csv").open("w", newline="") as f:
        c = csv.writer(f)
        c.writerow(
            [
                "steering_seed",
                "throttle_seed",
                "steering_grade",
                "throttle_grade",
                "return",
                "landed",
            ]
        )
        for (s, t), val in np.ndenumerate(scores[:, :, 0]):
            c.writerow(
                [seeds[s], seeds[t], grades[s, 0], grades[t, 1], val, scores[s, t, 2]]
            )
    rows += [
        "",
        "## Can we choose specialists using only their original grades?",
        "",
        f"Selecting the best on each original drill picked steering seed {seeds[i]} and throttle seed {seeds[j]}. That pairing scored {scores[i, j, 0]:.1f} points with {scores[i, j, 2]:.2%} landings. The mean over [all 144 pairings](pairs.csv) was {scores[:, :, 0].mean():.1f} with {scores[:, :, 2].mean():.2%} landings. The chosen pair ranked {1 + int((scores[:, :, 0] > scores[i, j, 0]).sum())} of 144 by return.",
        "",
        "This selection used 512 identical new starts per source drill. Every combination then faced the same 32 new landings before full-task training. Reusing each specialist in 12 pairs creates dependence. This single library tests a simple selection rule and leaves prediction of compatibility on a new library open.",
        "",
        "All intervals resample paired training seeds 20,000 times, conditional on these starts and the fixed curriculum. These are exploratory comparisons without multiple-testing correction. Small differences cannot establish equivalence or superiority.",
        "",
    ]
    (root / "REPORT.md").write_text("\n".join(rows))
    with (root / "scores.csv").open("w", newline="") as f:
        c = csv.writer(f)
        c.writerow(
            [
                "arm",
                "seed",
                "qualified",
                "lesson_actions",
                "lander_actions",
                "total_actions",
                "ppo_updates",
                "lesson_s",
                "lander_s",
                "training_s",
                "with_checks_s",
                "final_return",
                "final_length",
                "final_landed",
            ]
        )
        c.writerows(records)
    with (root / "matrices.csv").open("w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["arm", "seed", "direction", "update", *meta["metrics"]])
        for a in ("full", "cross"):
            for i, s in enumerate(seeds):
                for t, pair in enumerate(ranks[a][i]):
                    for direction, vals in zip(meta["directions"], pair, strict=True):
                        c.writerow(
                            [a, s, direction, t, *[round(float(v), 7) for v in vals]]
                        )
    with (root / "probes.csv").open("w", newline="") as f:
        c = csv.writer(f)
        c.writerow(["seed", "policy", "return", "length", "landed"])
        for i, s in enumerate(seeds):
            for label, z in zip(
                (*CUTS, "Frozen rank 1", "Frozen rank 4"),
                [*probe[i], *compressed[i, 1:]],
                strict=True,
            ):
                c.writerow([s, label, *z])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    report(p.parse_args().folder)
