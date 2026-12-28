"""A compact visual summary of measured learning speed and repeated transfer."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter

INK, MUTED, GRID = "#152D3C", "#536879", "#DEE6EC"
GREEN, BLUE, BRICK, GOLD = "#037A62", "#335BB1", "#BA4C38", "#A66914"


def learning(root, d, seq, times, hits):
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "legend.frameon": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.6))
    fig.subplots_adjust(
        left=0.075, right=0.96, top=0.83, bottom=0.12, hspace=0.64, wspace=0.24
    )
    fig.text(
        0.075,
        0.937,
        "How much does the previous maze help?",
        weight="bold",
        fontsize=22,
    )
    fig.text(
        0.075,
        0.899,
        f"{len(d['seeds'])} paired runs   /   8 × 8 mazes   /   Criterion reached after solving at least 57 of 63 starts at three consecutive checks",
        color=MUTED,
        fontsize=11,
    )
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=0.85)
        ax.tick_params(length=0, pad=7)

    def heading(ax, title):
        ax.set_title(title, loc="left", pad=18, weight="bold", fontsize=13, color=INK)

    def cdf(ax, title, curves):
        heading(ax, title)
        steps = d["steps"]
        for key, i, label, color, style in curves:
            reached = (steps[:, None] >= times[key][i]) & hits[key][i]
            ax.step(
                steps,
                reached.mean(1),
                where="post",
                label=label,
                color=color,
                linestyle=style,
                lw=2.3,
            )
        ax.set(xlim=(0, steps[-1]), ylim=(0, 1.03), yticks=np.arange(0, 1.01, 0.25))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.xaxis.set_major_formatter(
            FuncFormatter(
                lambda v, _: f"{v / 1000:g}k" if v and steps[-1] > 5000 else f"{v:g}"
            )
        )
        ax.set_xlabel("Training moves", labelpad=7)
        ax.legend(loc="lower right", fontsize=9.5)

    cdf(
        axes[0, 0],
        "Runs reaching the criterion on maze B",
        [
            ("B_warm", 0, "From A, same goal", GREEN, "-"),
            ("moved_warm", 0, "From A, new goal", BLUE, "-"),
            ("B_fresh", 0, "Fresh, same goal", INK, "--"),
            ("moved_fresh", 0, "Fresh, new goal", MUTED, ":"),
        ],
    )
    cdf(
        axes[0, 1],
        "Runs reaching the criterion on the first gated maze",
        [
            ("A", 6, "Frozen logic reader", GREEN, "-"),
            ("A", 3, "Fresh network", INK, "--"),
            ("A", 5, "Fine-tuned logic network", BRICK, "-"),
        ],
    )

    ax = axes[1, 0]
    if seq is not None:
        heading(ax, "Mean moves with new walls and a new goal each time")
        x = np.arange(1, len(seq["at"]) + 1)
        for i, label, color, style in [
            (0, "Fresh", INK, "--"),
            (1, "Continual", GREEN, "-"),
            (2, "Logic first", BLUE, "-"),
            (3, "Symbols first", GOLD, ":"),
        ]:
            ax.plot(
                x,
                seq["at"][:, i].mean(1),
                style,
                color=color,
                label=label,
                lw=2,
                marker="o",
                ms=4,
            )
        lo, hi = seq["at"].mean(2).min(), seq["at"].mean(2).max()
        ax.set(
            xlim=(0.8, len(x) + 0.2),
            ylim=(max(0, lo - 0.12 * (hi - lo + 10)), hi + 0.31 * (hi - lo + 10)),
        )
        if len(x) <= 15:
            ax.set_xticks(x)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_xlabel("Maze number", labelpad=7)
        ax.legend(
            ncol=4,
            loc="upper center",
            fontsize=9.2,
            handlelength=1.5,
            columnspacing=1.2,
        )
    else:
        cdf(
            ax,
            "Runs reaching the criterion on the first plain maze",
            [
                ("A", 0, "Fresh", INK, "--"),
                ("A", 1, "Symbols first", GOLD, ":"),
                ("A", 2, "Logic first", BLUE, "-"),
            ],
        )

    ax = axes[1, 1]
    heading(ax, "Starts solved on maze A before and after B")
    y = [d["A"][0, :, -1].mean(), d["A_after_B"][0].mean(), d["A_restored"][0].mean()]
    ax.bar([0, 1, 2], y, width=0.59, color=[BLUE, BRICK, GREEN])
    ax.set(ylim=(0, 1.16), yticks=np.arange(0, 1.01, 0.25))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xticks([0, 1, 2], ["Trained on A", "After B", "Restored A"])
    for i, v in enumerate(y):
        ax.text(i, v + 0.04, f"{v:.1%}", ha="center", weight="bold", fontsize=11)
    fig.text(
        0.075,
        0.04,
        "Paired runs use the full budget on A. The sequence carries forward the first qualifying checkpoint. Maze counts exclude earlier pretraining.",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(root / "learning.png", dpi=140)
    plt.close(fig)
