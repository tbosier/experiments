"""Build the text and plots from offline, per-window measurements only."""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
INK = "#182d40"
MUTED = "#506375"
RUST = "#b84e23"
TEAL = "#00766c"
VIOLET = "#79509a"


def summary(scores):
    loss, acc = scores.mean(0)
    return np.exp(loss), 100 * acc


def uncertainty(diff):
    """Paired, contiguous 16-window block bootstrap, including the short tail."""
    blocks = np.arange(0, len(diff), 16)
    sums = np.add.reduceat(diff, blocks)
    counts = np.diff(np.r_[blocks, len(diff)])
    rng = np.random.default_rng(7161)
    sample = rng.integers(len(blocks), size=(10000, len(blocks)))
    est = sums[sample].sum(1) / counts[sample].sum(1)
    lo, hi = np.quantile(est, (0.025, 0.975))
    return f"{diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"


def single(folder):
    cfg = json.loads((folder / "config.json").read_text())
    base = np.load(folder / "test-base.npz")["scores"]
    test = [np.load(folder / f"test-{s}.npz") for s in cfg["seeds"]]
    methods = test[0]["methods"].tolist()
    scores = dict(
        zip(methods, np.stack([z["scores"] for z in test]).mean(0), strict=True)
    )
    py = np.load(folder / "python.npz")
    spectra = [np.load(folder / f"spectrum-{s}.npz") for s in cfg["seeds"]]
    used = spectra[0]["sizes"]
    power = np.stack([s["energy"].sum(0) for s in spectra])
    energy = dict(zip(cfg["ranks"], (power[:, 1:] / power[:, :1]).mean(0), strict=True))
    storage = {f"r{r}": int(n[0]) for r, n in zip(cfg["ranks"], used, strict=True)}
    storage.update(base=0, dense=2 * cfg["updated"], permuted4=storage["r4"])
    py_scores = {"base": py["base"]}
    for name in ("dense", "r1", "r4", "r16", "r64", "r128"):
        py_scores[name] = np.mean(
            [
                py[f"dense-{s}" if name == "dense" else f"{s}-{name}"]
                for s in cfg["seeds"]
            ],
            axis=0,
        )
    if (folder / "direct.npz").exists():
        low = np.load(folder / "direct.npz")
        scores["direct"] = low["scores"]
        storage["direct"] = int(low["bytes"])
        assert storage["direct"] == storage["r4"]
        py_scores["direct"] = py["direct"]
    scores = {"base": base, **scores}
    dense = scores["dense"]
    original = cfg["parameters"] * 2
    train = [np.load(folder / f"training-{s}.npz") for s in cfg["seeds"]]
    rows = [
        f"## SmolLM2-{cfg['size']}",
        "",
        f"{len(test)} training order(s), {cfg['matrices']} matrices, {cfg['updated']:,} updated parameters. The original model contains {original / 1e6:.2f} MB of BF16 parameters. Training took {np.mean([t['seconds'] for t in train]):.1f} s per pass on average. Computing the singular directions for the changes took {np.mean([s['seconds'] for s in spectra]):.1f} s on CPU. These exclude evaluation, loading and serialization.",
        "",
        "| Update | Extra MB | Dense update / stored bytes | Perplexity ↓ | Top-1 accuracy | Loss improvement kept | Squared change kept | Python perplexity ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    names = {
        "base": "Original",
        "dense": "All changes",
        "permuted4": "Rank 4 shuffled",
        "direct": "Train rank 4 directly",
    }
    results = {}
    for name, value in scores.items():
        ppl, acc = summary(value)
        gain = (base[:, 0] - value[:, 0]).mean() / (base[:, 0] - dense[:, 0]).mean()
        n = storage[name]
        ratio = f"{storage['dense'] / n:.1f}×" if n else "—"
        e = f"{energy[int(name[1:])]:.1%}" if name.startswith("r") else "—"
        py_ppl = f"{summary(py_scores[name])[0]:.3f}" if name in py_scores else "—"
        title = names.get(name, f"Rank {name[1:]}")
        rows.append(
            f"| {title} | {n / 1e6:.3f} | {ratio} | {ppl:.3f} | {acc:.2f}% | {gain:.1%} | {e} | {py_ppl} |"
        )
        results[name] = (n / 1e6, ppl, acc, gain)
    rows += [
        "",
        f"Each score covers {len(base) * 255:,} WikiText-2 test predictions. The Python check used {len(py['base']) * 255:,} predictions from four CPython {py['version']!s} modules. Removing the patch restored the original weights. Training directly at rank four was tried once on 135M, with a separate learning rate and the same training token order as seed 73.",
        "",
        "### Difference from the full update",
        "",
        "Positive values mean higher loss in nats per prediction. Intervals are conditional on the trained weights. The direct training comparison uses the paired dense run for seed 73.",
        "",
        "| Update | Mean extra loss and 95% paired interval |",
        "|---|---:|",
    ]
    for name in scores:
        if name != "dense":
            ref = test[0]["scores"][0] if name == "direct" else dense
            rows.append(
                f"| {names.get(name, 'Rank ' + name[1:])} | {uncertainty(scores[name][:, 0] - ref[:, 0])} |"
            )
    absolute = np.load(folder / "test-absolute.npz")
    rows += [
        "",
        "### What if we replace the original matrices?",
        "",
        "Here the pretrained attention and feed-forward matrices themselves are truncated. The embedding table and normalizations remain intact. The totals include them. This control received no retraining.",
        "",
        "| Model | Total MB | Perplexity ↓ | Top-1 accuracy |",
        "|---|---:|---:|---:|",
        f"| Original | {original / 1e6:.2f} | {summary(base)[0]:.2f} | {summary(base)[1]:.3f}% |",
    ]
    for name, s in zip(absolute["methods"], absolute["scores"], strict=True):
        ppl, acc = summary(s)
        rows.append(
            f"| Rank {name[1:]} | {(original - storage['dense'] + storage[name]) / 1e6:.2f} | {ppl:,.0f} | {acc:.3f}% |"
        )
    rows += [""]
    return rows, results


def plot(data, root):
    plt.rcParams.update(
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
    )
    fig, ax = plt.subplots(figsize=(11, 5.7))
    fig.subplots_adjust(left=0.11, right=0.94, top=0.74, bottom=0.185)
    fig.text(
        0.08,
        0.90,
        "How much of the WikiText improvement fits in a small update?",
        weight="bold",
        fontsize=17,
    )
    fig.text(
        0.08,
        0.831,
        "Share of the reduction in test log loss after adapting a pretrained language model",
        color=MUTED,
        fontsize=11,
    )
    for name, r, color in zip(("135M", "360M"), data, (TEAL, RUST), strict=True):
        names = ["r1", "r4", "r16", "r64", "r128", "dense"]
        x = [r[k][0] for k in names]
        y = [100 * r[k][3] for k in names]
        ax.plot(x, y, color=color, marker="o", lw=2.3, label=f"SmolLM2-{name}")
        for i, label in enumerate(("1", "4", "16", "64", "128", "Full")):
            ax.annotate(
                label,
                (x[i], y[i]),
                xytext=(0, 8 if name == "135M" else -15),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                color=color,
            )
    ax.set_xscale("log")
    ax.set_ylim(32, 108)
    ax.set_yticks([40, 60, 80, 100], ["40%", "60%", "80%", "100%"])
    ax.grid(axis="y", color="#e4ebed")
    ax.set_xticks(
        [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500],
        ["0.5", "1", "2", "5", "10", "20", "50", "100", "200", "500"],
    )
    ax.legend(loc="lower right", frameon=False)
    ax.set_xlabel("Additional FP16 weights in MB  ·  logarithmic scale", labelpad=9)
    fig.text(
        0.08,
        0.035,
        "Point labels give rank per matrix. Each update needs its original model. Full refers to all trained changes.",
        color=MUTED,
        fontsize=9,
    )
    fig.savefig(root / "comparison.png", dpi=160)
    plt.close(fig)


def report(root=ROOT):
    lines = [
        "# What survives after compressing a language-model update?",
        "",
        "[Setup and interpretation](README.md) · [Eight-chunk experiment](chain/REPORT.md) · [Scores](scores.csv)",
        "",
        "![Share of the test-loss improvement by update size](comparison.png)",
        "",
        "The main comparison stores one extra set of changes to an existing model. Ranks apply separately to each matrix. Perplexity is the exponential of mean negative log probability. Lower values mean better predictions. The improvement kept is the reduction in mean log loss relative to the original, divided by the improvement from storing every change. It is not a percentage of all the knowledge in a model.",
        "",
    ]
    data = []
    with (root / "scores.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["model", "update", "extra_mb", "ppl", "top1_pct", "fraction_of_loss_gain"]
        )
        for size in ("135", "360"):
            rows, r = single(root / ("smol" + size))
            data.append(r)
            lines += rows
            for method, measure in r.items():
                writer.writerow([size + "M", method, *measure])
    lines += [
        "Intervals resample adjacent groups of 16 test windows together, 10,000 times, after averaging over available training runs. They capture sensitivity to the test text. They do not cover model selection, new training orders or domains. MB denotes one million bytes of weights, excluding headers, code, tokenizer, optimizer state and runtime buffers.",
        "",
    ]
    plot(data, root)
    (root / "REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    report()
