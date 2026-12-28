"""Paired estimates and plots. No GPU, model loading or retraining required."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

STAGES = ("A", "B_fresh", "B_warm", "moved_fresh", "moved_warm")
LABELS = (
    "First maze",
    "New walls, fresh",
    "New walls, from A",
    "New walls and goal, fresh",
    "New walls and goal, from A",
)


def crossing(curve):
    """Index of the third consecutive qualifying evaluation, capped at the last."""
    ok = curve >= 0.90
    confirmed = ok[..., 2:] & ok[..., 1:-1] & ok[..., :-2]
    hit = confirmed.any(-1)
    return np.where(hit, confirmed.argmax(-1) + 2, curve.shape[-1] - 1), hit


def paired(x, draws):
    """Resample the independent seed blocks, preserving within-block pairing."""
    low, high = np.quantile(x[draws].mean(axis=1), [0.025, 0.975])
    return f"{x.mean():+,.1f} | {low:+,.1f} to {high:+,.1f} | {(x > 0).sum()} / {(x == 0).sum()} / {(x < 0).sum()}"


def analyze(root, plot=True):
    meta = json.loads((root / "run.json").read_text())
    cfg = meta["config"]
    d = dict(np.load(root / "data.npz"))
    cases = meta["cases"]
    n = cfg["seeds"]
    draws = np.random.default_rng(335).integers(0, n, (10000, n))
    pre_cost = cfg["pre_steps"] * cfg["batch"]
    rows = [
        "# Measured transfer",
        "",
        (
            f"We ran {n} paired seeds on {meta['hardware'] or cfg['device']}. Each maze allowed {d['steps'][-1]:,} training moves. "
            f"We tested the greedy policy every {d['steps'][1]:,} moves. The clock stops at the third consecutive check with at least 57 of 63 starts solved. "
            "We count misses at the cap and report them separately. Late failures after a crossing are possible."
        ),
        "",
        "![Learning and retention](learning.png)" if plot else "",
        "",
        "## Interactions saved",
        "",
        (
            "Positive savings mean the second method reached the criterion sooner. The 95% percentile intervals use 10,000 paired bootstrap samples over seeds. "
            "These are exploratory comparisons with no multiplicity adjustment. A tie includes two capped misses."
        ),
        "",
        "| Baseline → alternative | Mean moves saved | 95% interval | Wins / ties / losses |",
        "|---|---:|---:|---:|",
    ]
    times, hits, indexes = {}, {}, {}
    samples = []
    for stage in STAGES:
        idx, hit = crossing(d[stage])
        indexes[stage], hits[stage], times[stage] = idx, hit, d["steps"][idx]
        for c, case in enumerate(cases):
            for i, seed in enumerate(d["seeds"]):
                samples.append(
                    [
                        stage,
                        case,
                        seed,
                        times[stage][c, i],
                        int(hit[c, i]),
                        d[stage][c, i, 0],
                        d[stage][c, i, -1],
                    ]
                )
    with (root / "thresholds.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "stage",
                "case",
                "seed",
                "capped_interactions",
                "reached",
                "initial_success",
                "final_success",
            ]
        )
        writer.writerows(samples)

    def compare(label, x, y):
        rows.append(f"| {label} | {paired(x - y, draws)} |")

    a = times["A"]
    compare("A, plain · scratch → logic", a[0], a[2])
    compare("A, plain · symbols → logic", a[1], a[2])
    compare("A, gates · scratch → logic", a[3], a[5])
    compare("A, gates · scratch → frozen reader", a[3], a[6])
    compare("A, gates · logic → frozen reader", a[5], a[6])
    for prefix, name in (("B", "B, fixed goal"), ("moved", "B, changed goal")):
        for i, label in enumerate(["scratch", "symbols", "logic"]):
            compare(
                f"{name} · {label} → {label} plus A",
                times[prefix + "_fresh"][i],
                times[prefix + "_warm"][i],
            )
    compare("B, fixed goal · A → logic plus A", times["B_warm"][0], times["B_warm"][2])
    compare(
        "B, gates · trained directly → used reader throughout",
        times["B_warm"][3],
        times["B_warm"][6],
    )
    compare(
        "A helped more with the same goal than with a new one",
        times["B_fresh"][0] - times["B_warm"][0],
        times["moved_fresh"][0] - times["moved_warm"][0],
    )
    rows += ["", "## Sequential training", ""]
    seq_path = root / "sequence" / "sequence.npz"
    seq = dict(np.load(seq_path)) if seq_path.is_file() else None
    if seq is not None:
        total = seq["at"].sum(axis=0)
        count = len(seq["at"])
        rows += [
            (
                f"Each of the {count} mazes has new walls and a different goal from its predecessor. We carry forward only the first qualifying checkpoint, or the final checkpoint on a miss. "
                f"Counting each bandit decision and maze move once adds {pre_cost:,} decisions to each pretrained condition. "
                "This accounting does not assume equal computational cost or difficulty."
            ),
            "",
            "| Method | Maze moves | All decisions | Misses | Maze 1 when saved | Maze 1 at end |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for i, label in enumerate(seq["conditions"]):
            mean = total[i].mean()
            rows.append(
                f"| {label} | {mean:,.1f} | {mean + (pre_cost if i >= 2 else 0):,.1f} | "
                f"{(~seq['hit'][:, i]).sum()} / {n * count} | {seq['saved'][0, i].mean():.1%} | "
                f"{seq['return_to_first'][i].mean():.1%} |"
            )
        rows += [
            "",
            "| Baseline → alternative | Mean saved | 95% interval | Wins / ties / losses |",
            "|---|---:|---:|---:|",
        ]
        compare("Maze moves · fresh each time → continual", total[0], total[1])
        compare("Maze moves · continual → logic", total[1], total[2])
        compare("Maze moves · symbols → logic", total[3], total[2])
        compare("All decisions · continual → logic", total[1], total[2] + pre_cost)
        compare(
            "All decisions · fresh each time → logic", total[0], total[2] + pre_cost
        )
        compare(f"Continual · maze 2 → maze {count}", seq["at"][1, 1], seq["at"][-1, 1])
        rows += [
            "",
            "| Maze | Fresh | Continual | Logic first | Symbols first |",
            "|---:|---:|---:|---:|---:|",
        ]
        for stage, vals in enumerate(seq["at"].mean(2), 1):
            rows.append(f"| {stage} | " + " | ".join(f"{v:,.1f}" for v in vals) + " |")
    else:
        rows.append("Run sequence.py to add the longer comparison.")
    rows += [
        "",
        "## What survived training on B",
        "",
        (
            "A and B each used the full training budget here. Rewording B resamples the Boolean expression independently for every directional passage while preserving its truth and all walls. "
            "The frozen reader runs separately. The quiz columns test the navigation network itself, so the reader row omits that score."
        ),
        "",
        "| Case | A saved | A after B | A restored | B after rewording | Logic quiz after A | Logic quiz after B |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for c, case in enumerate(cases):
        quiz = (
            "— | —"
            if c == 6
            else f"{d['A_quiz'][c, 1].mean():.1%} | {d['B_quiz'][c, 1].mean():.1%}"
        )
        rows.append(
            f"| {case} | {d['A'][c, :, -1].mean():.1%} | {d['A_after_B'][c].mean():.1%} | "
            f"{d['A_restored'][c].mean():.1%} | {d['B_reworded'][c].mean():.1%} | {quiz} |"
        )
    rows += [
        "",
        (
            f"Initial quiz accuracy was {d['pre_quiz'][2, 1].mean():.2%} for logic and "
            f"{d['pre_quiz'][1, 0].mean():.2%} for symbols. Each seed saw 1,024 new menus from the same finite vocabulary. "
            f"The extracted reader classified {d['reader_acc'].mean():.2%} of truth table entries correctly."
        ),
    ]
    if (root / "recall.json").exists():
        recalled = json.loads((root / "recall.json").read_text())
        rows += [
            "",
            (
                "Independent CPU replay of both saved formats matched the corresponding GPU solve rates. "
                f"On B before adaptation, A’s ordinary action table solved {np.mean(recalled['plain_scratch']['A_table_on_B']):.1%} of starts. "
                f"A’s network solved {np.mean(recalled['plain_scratch']['A_net_on_B']):.1%}."
            ),
        ]
    if (root / "holdout.npz").exists():
        check = dict(np.load(root / "holdout.npz"))
        novel = check["novel"].mean(0)
        low, high = np.quantile(novel[draws].mean(1), [0.025, 0.975])
        rows += [
            "",
            "## Does the Boolean rule generalize?",
            "",
            (
                f"We retrained from scratch in four folds. Each excludes all 16 entries for one combination of the two NOT flags. "
                f"Each operator and each individual flag value still occurs in training. The same {n} seeds appear in every fold. "
                "We averaged folds within seed before resampling. This diagnostic used separate networks from the maze runs."
            ),
            "",
            (
                f"Four-choice accuracy averaged {check['seen'].mean():.2%} on new menus of trained entries and {novel.mean():.2%} "
                f"on menus made entirely of withheld entries (95% interval {low:.2%} to {high:.2%}, chance 25%). "
                f"The extracted bits classified {check['reader'].mean():.2%} of withheld entries correctly. "
                "Always predicting true would score 56.25% on the individual entries. The two measures use different tasks and baselines."
            ),
            "",
            "| Omitted negations | Familiar choices | Withheld choices | Withheld truth bits |",
            "|---|---:|---:|---:|",
        ]
        for i, label in enumerate(("Neither", "P only", "Q only", "Both")):
            rows.append(
                f"| {label} | {check['seen'][i].mean():.2%} | {check['novel'][i].mean():.2%} | {check['reader'][i].mean():.2%} |"
            )
    rows += [
        "",
        "## Full-budget runs",
        "",
        (
            "The first maze always received the entire budget before transfer. “Fresh” skips A but keeps any indicated pretraining. "
            "“From A” loads A’s saved weights. Both use a new optimizer and replay buffer. Times below are elapsed times to the recorded checks in a shared GPU batch. "
            "They include evaluation and exclude model loading, setup and pretraining. They are throughput measurements for this run, with all cases and seeds running concurrently."
        ),
        "",
        f"The paired experiment took {meta['seconds']:.2f} s, including {meta['pre_seconds']:.2f} s in bandit training. "
        f"Full B training with both branches lasted {d['B_seconds'][-1]:.2f} s. "
        + (
            f"The separate sequence took {float(seq['seconds']):.2f} s, including discarded updates to keep batches full."
            if seq is not None
            else ""
        ),
    ]
    for stage, label in zip(STAGES, LABELS):
        wall = d[stage.split("_")[0] + "_seconds"]
        rows += [
            "",
            f"### {label}",
            "",
            "| Case | Mean moves | Median | Misses | Before | At cap | Mean elapsed at check |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for c, case in enumerate(cases):
            t = times[stage][c]
            curve = d[stage][c]
            rows.append(
                f"| {case} | {t.mean():,.1f} | {np.median(t):,.0f} | {n - hits[stage][c].sum()} | "
                f"{curve[:, 0].mean():.1%} | {curve[:, -1].mean():.1%} | {wall[indexes[stage][c]].mean():.2f} s |"
            )
    (root / "REPORT.md").write_text("\n".join(rows) + "\n")
    if plot:
        from figures import learning

        learning(root, d, seq, times, hits)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args()
    analyze(args.run, not args.no_plot)
