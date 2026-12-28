"""Static scientific panels for the reproduction report."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

INK = "#173949"
TEAL = "#00755C"
BLUE = "#3461AA"
RUST = "#BC5231"
GRAY = "#597080"
GRID = "#E0E8EA"


def compare(root, z, head, direct, table, old, recoded, methods, mix, probes):
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": GRAY,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.spines.bottom": False,
            "ytick.color": GRAY,
            "xtick.color": GRAY,
            "legend.frameon": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.subplots_adjust(
        left=0.075, right=0.97, top=0.804, bottom=0.113, hspace=0.69, wspace=0.26
    )
    fig.text(
        0.075,
        0.954,
        "How much of a learned rule can the agent reuse?",
        weight="bold",
        fontsize=21,
    )
    fig.text(
        0.075,
        0.919,
        f"{z.shape[1]} confirmation agents   /   Matched starting weights   /   New input patterns held out across every rule",
        color=GRAY,
        fontsize=11,
    )

    def panel(ax, title, subtitle):
        ax.text(0, 1.19, title, fontsize=13, fontweight="bold", transform=ax.transAxes)
        ax.text(0, 1.075, subtitle, transform=ax.transAxes, color=GRAY, fontsize=10)
        ax.tick_params(length=0, pad=7)
        ax.set_axisbelow(True)
        ax.set(ylim=(0, 1.03), yticks=np.arange(0, 1.01, 0.25))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color=GRID)

    a, b, c, d = axes.flat
    panel(
        a,
        "Broader practice helped with two-rule choices",
        "Direct network before adaptation. Each dot is one curriculum.",
    )
    for i in range(1, 7):
        group = np.sort([z[j].mean() for j in range(1, 64) if j.bit_count() == i])
        xx = (
            np.full(len(group), i) + np.linspace(-0.15, 0.15, len(group))
            if len(group) > 1
            else [i]
        )
        a.scatter(xx, group, s=28, alpha=0.65, color=BLUE, edgecolor="none")
        a.text(
            i,
            max(group) + 0.047,
            f"{group.mean():.1%}",
            ha="center",
            weight="bold",
            color=TEAL,
        )
        a.plot([i - 0.21, i + 0.21], [group.mean()] * 2, color=TEAL, lw=2.5)
    a.set(
        xlim=(0.55, 6.5),
        xticks=np.arange(1, 7),
        ylim=(0.12, 0.71),
        yticks=[0.15, 0.25, 0.35, 0.45, 0.55, 0.65],
    )
    a.axhline(0.25, ls=":", lw=1.4, color=GRAY)
    a.set_xlabel("Rule families practiced • labels show the group mean", labelpad=8)
    panel(
        b,
        "A small controller learned new ways to combine rules",
        "Mean accuracy on held-out pairs across four successive tasks.",
    )
    x = np.arange(len(probes))
    for vals, name, color, ls in [
        (table, "Table", TEAL, "-"),
        (head, "Neural controller", BLUE, "--"),
        (direct, "Full network", RUST, "-"),
    ]:
        b.plot(x, vals.mean(0), ls, marker="o", ms=4.5, lw=2.2, color=color, label=name)
    b.set(xticks=x, xticklabels=[f"{q:,}" for q in probes])
    b.legend(
        loc="lower right", ncols=3, fontsize=9, handlelength=1.7, columnspacing=1.2
    )
    b.set_xlabel("New decisions per task • checkpoints equally spaced", labelpad=8)
    panel(
        c,
        "Rehearsal preserved the old maze",
        "Share of starts solved on maze B while practicing new rules.",
    )
    for i, label, color, ls in [
        (3, "Interleaved + maze replay", TEAL, "-"),
        (4, "Interleaved", BLUE, "-"),
        (0, "Separate blocks", RUST, "--"),
    ]:
        c.plot(old[i].mean(0), ls, marker="o", ms=4.5, lw=2.2, color=color, label=label)
    c.set(
        xticks=np.arange(7),
        xticklabels=["0", "⅙", "⅓", "½", "⅔", "⅚", "End"],
        ylim=(0, 1.045),
    )
    c.set_xlabel("Share of practice completed", labelpad=8)
    c.legend(loc="center right", bbox_to_anchor=(1, 0.75), fontsize=9.3)
    panel(
        d,
        "New statements exposed brittle navigation",
        "Starts solved after recoding every passage in the locked mazes.",
    )
    labels = ["Full network", "Specialists", "Mixed reader", "Specialists, 6×"]
    vals = [
        recoded[methods.index(m)].mean()
        for m in [mix, "bank_equal", "mixed_reader", "bank_long"]
    ]
    d.set(ylim=(0, 1.15), xticks=range(4), xticklabels=labels)
    d.bar(range(4), vals, width=0.56, color=[RUST, BLUE, TEAL, GRAY])
    for i, v in enumerate(vals):
        d.text(i, v + 0.04, f"{v:.1%}", ha="center", weight="bold")
    d.set_xlabel("6× specialists received six times the practice budget", labelpad=8)
    fig.text(
        0.075,
        0.031,
        "The controller and table receive two predicted bits and a task cue. Navigation uses a supplied interface to check both clauses of a passage.",
        color=GRAY,
    )
    fig.savefig(root / "comparison.png", dpi=132)
    plt.close(fig)
