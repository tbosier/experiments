"""Compare predictions and steps on the novel using the archived scores."""

import csv
import json
from pathlib import Path

import numpy as np

from report import INK, MUTED, RUST, TEAL, VIOLET, plt, summary, uncertainty

ROOT = Path(__file__).resolve().parent

START = {"base": "Original", "roll": "Rolling WikiText", "full": "Continuous WikiText"}
METHOD = {
    "full": "Ordinary",
    "roll": "Recompress",
    "reset": "Reset only",
    "split": "Second patch",
    "direct": "Train factors",
}
ORDER = (
    "base-full",
    "roll-full",
    "full-full",
    "base-roll",
    "roll-roll",
    "full-roll",
    "roll-reset",
    "roll-split",
    "base-direct",
    "roll-direct",
)


def crossing(steps, values, threshold):
    return next(
        (int(s) for s, v in zip(steps, values, strict=True) if v <= threshold), None
    )


def target_ppl(ppl, fraction):
    """Interpolate in mean log loss, the optimized quantity."""
    return np.exp((1 - fraction) * np.log(ppl[0]) + fraction * np.log(ppl[-1]))


def load(path):
    with np.load(path) as f:
        return dict(f)


def write_table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def chart(out, steps, curves, results, goal):
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(12.6, 5.55), gridspec_kw={"width_ratios": [1.15, 1]}
    )
    fig.subplots_adjust(left=0.069, right=0.98, bottom=0.23, top=0.76, wspace=0.26)
    fig.text(
        0.025,
        0.921,
        "From WikiText to War and Peace",
        weight="bold",
        color=INK,
        fontsize=19,
    )
    fig.text(
        0.025,
        0.861,
        "SmolLM2-135M   /   One pass through Books 1–10   /   Lower perplexity is better",
        color=MUTED,
        fontsize=11,
    )
    for ax, title in (
        (a, "How fast does it learn the book?"),
        (b, "What survives after 128 updates?"),
    ):
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=MUTED, length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e4eaee", lw=0.8)
        ax.set_title(title, loc="left", color=INK, fontsize=12, weight="bold", pad=10)
    treatments = [
        ("base-full", "Original → ordinary", INK),
        ("roll-full", "Wiki → ordinary", TEAL),
        ("roll-roll", "Wiki → recompress", RUST),
        ("roll-direct", "Wiki → train factors", VIOLET),
    ]
    keep = (steps % 16) == 0
    a.axhline(goal, color=MUTED, ls=":", lw=1.25)
    for name, label, color in treatments:
        a.plot(
            steps[keep],
            curves[name][keep],
            label=label,
            color=color,
            lw=2.1,
            marker="o",
            ms=4,
        )
    a.set_xticks(steps[keep])
    a.set_xlabel("Book updates", color=MUTED, labelpad=9)
    a.set_ylabel("Book 11 perplexity", color=MUTED)
    a.set_ylim(21.8, 29.25)
    a.legend(
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.205),
        fontsize=9,
        handlelength=1.6,
        columnspacing=1.3,
    )
    x = np.arange(4)
    for offset, column, color, label in (
        (-0.19, "book_ppl", INK, "Books 12–15"),
        (0.19, "wiki_ppl", TEAL, "WikiText test"),
    ):
        bars = b.bar(
            x + offset,
            [results[n][column] for n, _, _ in treatments],
            width=0.36,
            color=color,
            label=label,
        )
        b.bar_label(bars, fmt="%.1f", fontsize=9, color=INK, padding=3)
    b.set_ylim(0, 31)
    b.set_xticks(
        x,
        [
            "Original\nordinary",
            "Wiki\nordinary",
            "Wiki\nrecompress",
            "Wiki\ntrain factors",
        ],
        fontsize=9,
    )
    b.legend(
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.205),
        fontsize=9,
    )
    fig.text(
        0.98,
        0.017,
        "Wiki starts use one rolling 2.44 MB update. Dotted line marks 90% of the original model’s validation loss gain.",
        ha="right",
        color=MUTED,
        fontsize=8.75,
    )
    fig.savefig(out / "comparison.png", dpi=165, facecolor="white")
    plt.close(fig)


def report(out):
    cfg = json.loads((out / "config.json").read_text())
    extra = json.loads((out / "controls.json").read_text())
    assert set(ORDER) == set(cfg["arms"] + extra["arms"])
    steps = np.array(cfg["checks"])
    train, val, test = (n * (cfg["window"] - 1) for n in cfg["windows"])
    sources = load(out / "sources.npz")
    start = {name: load(out / f"start-{name}.npz") for name in START}
    d = {name: load(out / f"{name}.npz") for name in ORDER}
    curves = {
        name: np.exp(x["validation"][:, :, 0].mean(axis=1)) for name, x in d.items()
    }
    coarse = steps % cfg["compress_every"] == 0
    half, goal = (target_ppl(curves["base-full"], p) for p in (0.5, 0.9))
    stats = {}
    history = []
    for name, run in d.items():
        src, method = name.split("-")
        assert len(run["loss"]) == steps[-1] and run["test"].shape == (
            cfg["windows"][2],
            2,
        )
        np.testing.assert_allclose(
            run["validation"][0], d[src + "-full"]["validation"][0]
        )
        prior_steps = 0 if src == "base" else len(sources[src + "_loss"])
        prior_time = 0 if src == "base" else float(sources[src + "_s"])
        p, acc = summary(run["test"])
        w, wa = summary(run["wiki"])
        tt, ct = run["time"][-1]
        coarse_hits = [
            crossing(steps[coarse], curves[name][coarse], t) for t in (half, goal)
        ]
        stats[name] = {
            "arm": name,
            "extra_bytes": int(run["bytes"]),
            "source_steps": prior_steps,
            "book_steps": len(run["loss"]),
            "source_s": prior_time,
            "train_s": tt,
            "pack_s": ct,
            "book_s": tt + ct,
            "total_s": prior_time + tt + ct,
            "book_ppl": p,
            "book_acc": acc,
            "wiki_ppl": w,
            "wiki_acc": wa,
            "half_step_coarse": coarse_hits[0],
            "goal_step_coarse": coarse_hits[1],
        }
        before = iter(run["before"])
        for i, s in enumerate(steps):
            pre = (
                summary(next(before))[0]
                if s and coarse[i] and method in ("roll", "split")
                else None
            )
            history.append(
                {
                    "arm": name,
                    "step": s,
                    "train_s": run["time"][i, 0],
                    "pack_s": run["time"][i, 1],
                    "val_ppl": curves[name][i],
                    "before_packing_ppl": pre,
                }
            )
    write_table(out / "scores.csv", list(stats.values()))
    write_table(out / "validation.csv", history)
    rows = [
        "# Does WikiText practice save training on a novel?",
        "",
        "[Design and interpretation](README.md) · [Scores](scores.csv) · [Validation](validation.csv) · [Closer look at steps 64–96](steps.csv)",
        "",
        "![Book learning curves and test scores on both datasets](comparison.png)",
        "",
        f"All runs start with the same pretrained {cfg['model']}. Each book run sees {train:,} next-token targets in order. Book 11 supplies {val:,} validation targets. Books 12–15 supply {test:,} final test targets. The WikiText column uses the official WikiText-2 test split. Lower perplexity and higher top-1 accuracy are better.",
        "",
        "## Before the book",
        "",
        "| Start | Prior updates | Seconds | Book perplexity | Book accuracy | WikiText perplexity | WikiText accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, start_label in START.items():
        rec = stats[key + "-full"]
        p, a = summary(start[key]["test"])
        w, b = summary(start[key]["wiki"])
        rows.append(
            f"| {start_label} | {rec['source_steps']} | {rec['source_s']:.2f} | {p:.3f} | {a:.2f}% | {w:.3f} | {b:.2f}% |"
        )
    rows += [
        "",
        "## After one pass through Books 1–10",
        "",
        "| Start | Book method | Extra MB | Train s | Pack s | Book s | Both stages s | Book perplexity | Book accuracy | WikiText perplexity | WikiText accuracy |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in stats.items():
        key, method = name.split("-")
        rows.append(
            f"| {START[key]} | {METHOD[method]} | {r['extra_bytes'] / 1e6:.3f} | {r['train_s']:.2f} | {r['pack_s']:.2f} | {r['book_s']:.2f} | {r['total_s']:.2f} | {r['book_ppl']:.3f} | {r['book_acc']:.2f}% | {r['wiki_ppl']:.3f} | {r['wiki_acc']:.2f}% |"
        )
    rows += [
        "",
        f"All methods use {steps[-1]} book updates. The first six rows form the main comparison. The last four are follow-ups. Times on {cfg['device']} exclude loading, validation and test scoring. Both stages include the preceding WikiText pass if used. The 269.03 MB starting model is shared. Extra MB count FP16 factors without headers or the estimated cost of exporting all trained differences in FP16. Ordinary and reset-only scores use the FP32 master weights with GPU autocast.",
        "",
        "## How many steps to comparable performance?",
        "",
        f"Use the original model’s ordinary book run as a reference. Its validation perplexity fell from {curves['base-full'][0]:.3f} to {curves['base-full'][-1]:.3f}. A 50% share of this drop in mean log loss corresponds to perplexity {half:.3f}. A 90% share corresponds to {goal:.3f}. All rows use the same two thresholds. The first check at or below the threshold counts. A dash means it was never reached at a scheduled check.",
        "",
        "| Start | Book method | Steps to 50% | Steps to 90% |",
        "|---|---|---:|---:|",
    ]
    for name, r in stats.items():
        key, method = name.split("-")
        rows.append(
            f"| {START[key]} | {METHOD[method]} | {r['half_step_coarse'] or '—'} | {r['goal_step_coarse'] or '—'} |"
        )
    rows += [
        "",
        "The table above checks every 16 steps, after any compression. This spacing can exaggerate small differences. We replayed the ordinary runs with a warm GPU, measured every step from 64 through 96, and checked that training losses and overlapping validation scores matched the original trajectories. Times below come from the replay. Each earlier checkpoint through step 64 was above the 90% threshold.",
        "",
        "| Ordinary book training from | First step at 90% in this interval | Book seconds | Steps including WikiText | Seconds including WikiText |",
        "|---|---:|---:|---:|---:|",
    ]
    dense = []
    for key, start_label in START.items():
        z = load(out / f"steps-{key}.npz")
        r = stats[key + "-full"]
        for s, t, p in zip(z["step"], z["seconds"], z["ppl"], strict=True):
            dense.append({"start": key, "step": s, "seconds": t, "validation_ppl": p})
        step = crossing(z["step"], z["ppl"], goal)
        if step is None:
            rows.append(f"| {start_label} | — | — | — | — |")
        else:
            seconds = z["seconds"][z["step"] == step][0]
            rows.append(
                f"| {start_label} | {step} | {seconds:.2f} | {step + r['source_steps']} | {seconds + r['source_s']:.2f} |"
            )
    write_table(out / "steps.csv", dense)
    rows += [
        "",
        "## How large are the differences?",
        "",
        "Positive values mean the first method made worse predictions. These paired 95% intervals resample contiguous groups of 16 test windows 10,000 times. They reflect passage variation within each test set. Training order, hardware, other novels and model families can add further uncertainty.",
        "",
        "| First minus second | Book loss, nats per token | WikiText loss, nats per token |",
        "|---|---:|---:|",
    ]
    for one, two in (
        ("roll-full", "base-full"),
        ("full-full", "base-full"),
        ("roll-roll", "base-roll"),
        ("roll-roll", "roll-full"),
        ("roll-reset", "roll-full"),
        ("roll-split", "roll-roll"),
        ("roll-direct", "roll-roll"),
        ("roll-direct", "base-direct"),
    ):

        def label(name):
            k, m = name.split("-")
            return START[k] + " / " + METHOD[m].lower()

        intervals = [
            uncertainty(d[one][k][:, 0] - d[two][k][:, 0]) for k in ("test", "wiki")
        ]
        rows.append(
            f"| {label(one)} vs {label(two)} | {intervals[0]} | {intervals[1]} |"
        )
    rows += [
        "",
        "## If I keep only one version",
        "",
        "Both runs started book training from the rolling WikiText patch. We saved all parameters together in BF16, read them back into the same evaluation setup and rescored both tests. Actual file bytes include the safetensors header and exclude the tokenizer and configuration. Each file stands alone without the original weights or a patch.",
        "",
        "| Book method | Weight bytes | File bytes | Book perplexity | WikiText perplexity |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in ("full", "roll"):
        export = load(out / f"export-roll-{key}.npz")
        rows.append(
            f"| {METHOD[key]} | {int(export['weight_bytes']):,} | {int(export['file_bytes']):,} | {summary(export['test'])[0]:.3f} | {summary(export['wiki'])[0]:.3f} |"
        )
    (out / "REPORT.md").write_text("\n".join(rows) + "\n")
    chart(out, steps, curves, stats, goal)


if __name__ == "__main__":
    report(ROOT / "book")
