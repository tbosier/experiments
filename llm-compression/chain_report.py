"""Summarize the matched sequential-text comparison and leave-one-patch-out checks."""

import csv
import json
from pathlib import Path

import numpy as np

from report import INK, MUTED, RUST, TEAL, plt, summary, uncertainty

ROOT = Path(__file__).resolve().parent / "chain"
NAMES = {
    "base": "Pretrained",
    "continuous": "Continuous",
    "reset": "Reset optimizer only",
    "continuous-post-r32": "Continuous → rank 32",
    "reset-post-r32": "Reset → rank 32",
    "chain": "Eight rank-4 changes",
    "continuous-post-r4": "Continuous → rank 4",
    "reset-post-r4": "Reset → rank 4",
    "chain-post-r4": "Chain → rank 4",
    "rolling": "One rolling rank 4",
    "direct": "Train rank 4 directly",
}


def trajectory(z):
    return z["history"][:, :, 0].reshape(9, 8, -1).mean(-1)


def chart(root, arms, delta):
    with plt.rc_context(
        {
            "font.size": 10,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    ):
        fig, (left, right) = plt.subplots(
            1, 2, figsize=(13, 6.5), gridspec_kw={"width_ratios": [1.3, 1]}
        )
        fig.subplots_adjust(
            left=0.074, right=0.955, top=0.73, bottom=0.215, wspace=0.34
        )
        fig.text(
            0.068,
            0.895,
            "Do eight chunks turn into eight separate skills?",
            fontsize=20,
            weight="bold",
        )
        fig.text(
            0.07,
            0.833,
            "SmolLM2-135M   /   605 optimizer steps   /   The same 256 held-out passages at every checkpoint",
            color=MUTED,
            fontsize=11,
        )
        left.set_title(
            "Prediction on the reserved passages",
            loc="left",
            pad=13,
            weight="bold",
            fontsize=12,
        )
        for name, color, shape in zip(
            ("continuous", "chain", "rolling"),
            (INK, TEAL, RUST),
            ("o", "s", "^"),
            strict=True,
        ):
            y = np.exp(trajectory(arms[name]).mean(1))
            left.plot(
                np.arange(9),
                y,
                color=color,
                label=NAMES[name],
                lw=2.25,
                marker=shape,
                markersize=4,
            )
        left.set_xticks(range(9))
        left.grid(axis="y", color="#e3ebed")
        left.legend(loc="upper right", frameon=False)
        left.set_xlabel("Chunks trained", labelpad=9)
        left.set_ylabel("Perplexity  ·  lower is better")
        right.set_title(
            "Effect of removing one update",
            loc="left",
            weight="bold",
            pad=13,
            fontsize=12,
        )
        high = max(abs(delta.max()), abs(delta.min())) * 1000
        right.imshow(delta * 1000, cmap="RdBu_r", vmin=-high, vmax=high, aspect="auto")
        right.set_xticks(range(8), range(1, 9))
        right.set_yticks(range(8), range(1, 9))
        right.set_xlabel("Chunk supplying the held-out passage", labelpad=8)
        right.set_ylabel("Update removed")
        right.tick_params(length=0)
        for (i, j), v in np.ndenumerate(delta * 1000):
            right.text(
                j,
                i,
                f"{v:.1f}",
                ha="center",
                va="center",
                color="white" if abs(v) > 0.57 * high else INK,
                size=8,
            )
        fig.text(
            0.072,
            0.051,
            "Cells show extra log loss in thousandths of a nat per prediction. Red means worse. A distinct skill for each chunk might yield a darker diagonal.",
            fontsize=9.4,
            color=MUTED,
        )
        fig.savefig(root / "comparison.png", dpi=160)
        plt.close(fig)


def report(root):
    cfg = json.loads((root / "config.json").read_text())
    arms = {name: np.load(root / f"{name}.npz") for name in NAMES}
    removed = np.load(root / "removed.npz")
    delta = (
        (removed["omitted"] - removed["retained"])[:, :, 0].reshape(8, 8, -1).mean(2)
    )
    chart(root, arms, delta)
    base = arms["base"]["test"]
    normal = arms["continuous"]["test"]
    steps = sum(cfg["chunks"]) * (cfg["window"] - 1)
    lines = [
        "# Learning a text stream in eight pieces",
        "",
        "[Protocol](README.md) · [Summaries](scores.csv) · [Each checkpoint](history.csv) · [Omissions](removed.csv)",
        "",
        "![Prediction as more chunks arrive and the effects of omitting each patch](comparison.png)",
        "",
        f"All runs learned from the same {steps:,} next-token targets in the same order and used {cfg['updates']} optimizer steps. The test covers {len(base) * 255:,} predictions. The original 269.03 MB model is shared. Extra bytes count FP16 weight changes without file headers. Lower perplexity is better.",
        "",
        "| Treatment | Extra MB | Test perplexity | Accuracy | Loss improvement kept | Train s | Compress s | Total s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    records = []
    for name, tag in NAMES.items():
        z = arms[name]
        parent = arms[name.split("-post-")[0]]
        test = z["test"]
        ppl, acc = summary(test)
        loss = (base[:, 0] - test[:, 0]).mean() / (base[:, 0] - normal[:, 0]).mean()
        size = 0 if name == "base" else np.asarray(z["storage"]).reshape(-1)[-1].item()
        t = 0 if name == "base" else parent["training_s"].sum()
        p = (
            0
            if name == "base"
            else parent["packing_s"].sum()
            + (z["packing_s"].item() if "-post-" in name else 0.0)
        )
        records.append([name, size, ppl, acc, loss, t, p, t + p])
        lines.append(
            f"| {tag} | {size / 1e6:.3f} | {ppl:.3f} | {acc:.2f}% | {loss:.1%} | {t:.2f} | {p:.2f} | {t + p:.2f} |"
        )
    lines += [
        "",
        "The improvement kept is the share of the continuous run’s decrease in mean log loss, measured relative to the starting model. The clock excludes scoring, loading the original model, copying reference weights and independent replay verification. Compression includes SVD, writing and applying the patch. The reset rank-four comparison takes the first four directions of its rank-32 export and counts that export in its time.",
        "",
        "## Paired comparisons on the same test windows",
        "",
        "A positive difference means the first option made worse predictions. Intervals resample 16-window test blocks 10,000 times. This experiment uses one stream in corpus order. The intervals omit variation in training order.",
        "",
        "| First minus second | Extra nats per prediction, 95% interval |",
        "|---|---:|",
    ]
    for a, b in [
        ("reset", "continuous"),
        ("chain", "continuous"),
        ("chain", "continuous-post-r32"),
        ("chain", "reset-post-r32"),
        ("chain-post-r4", "continuous-post-r4"),
        ("chain-post-r4", "reset-post-r4"),
        ("rolling", "chain-post-r4"),
        ("direct", "rolling"),
    ]:
        lines.append(
            f"| {NAMES[a]} vs {NAMES[b]} | {uncertainty(arms[a]['test'][:, 0] - arms[b]['test'][:, 0])} |"
        )
    lines += [
        "",
        "## Earlier text",
        "",
        "The last 32 windows in every chunk were reserved before learning. The table reports perplexity on each group at three times. Later chunks can help an earlier one when their text has shared structure.",
        "",
        "| Chunk | Original | Chain just after this chunk | Chain at the end | Continuous at the end | Rolling at the end |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    c = np.exp(trajectory(arms["chain"]))
    for i in range(8):
        lines.append(
            f"| {i + 1} | {c[0, i]:.3f} | {c[i + 1, i]:.3f} | {c[-1, i]:.3f} | {np.exp(trajectory(arms['continuous'])[-1, i]):.3f} | {np.exp(trajectory(arms['rolling'])[-1, i]):.3f} |"
        )
    mine = delta.diagonal()
    other = (delta.sum(1) - mine) / 7
    lines += [
        "",
        "## Are the increments specific to individual chunks?",
        "",
        "We removed each update in turn and kept the other seven, without refitting. Loss increases below are thousandths of a nat per prediction on the reserved windows. Later weights were learned with the removed update present. This tests reliance on the saved changes, and cannot simulate training without a chunk.",
        "",
        "| Update removed | Its own text | Other seven groups |",
        "|---:|---:|---:|",
        *[
            f"| {i + 1} | {a * 1000:+.3f} | {b * 1000:+.3f} |"
            for i, (a, b) in enumerate(zip(mine, other, strict=True))
        ],
        f"| Mean | {mine.mean() * 1000:+.3f} | {other.mean() * 1000:+.3f} |",
        "",
        f"Omitting an update hurt its own group more than the average of the other groups in {int((mine > other).sum())} of eight cases. Consecutive chunks are arbitrary text segments. This is a descriptive diagnostic of shared predictions, with no semantic task boundaries supplied.",
        "",
    ]
    (root / "REPORT.md").write_text("\n".join(lines))
    with (root / "scores.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "treatment",
                "extra_bytes",
                "ppl",
                "top1_pct",
                "fraction_loss_gain",
                "train_s",
                "compress_s",
                "total_s",
            ]
        )
        w.writerows(records)
    with (root / "history.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["method", "trained_chunks", "heldout_chunk", "perplexity"])
        for method in cfg["arms"]:
            for (i, j), v in np.ndenumerate(np.exp(trajectory(arms[method]))):
                w.writerow([method, i, j + 1, v])
    np.savetxt(
        root / "removed.csv",
        delta,
        delimiter=",",
        header=",".join(f"group_{i}" for i in range(1, 9)),
        comments="",
    )


if __name__ == "__main__":
    report(ROOT)
