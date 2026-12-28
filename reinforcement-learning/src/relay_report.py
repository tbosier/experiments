"""Summarize paired transfer, task retention, and simultaneous storage costs."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {
    "scratch": "Scratch PPO",
    "cadence": "Scratch with infrequent pulses",
    "features": "Trained hidden layers, fresh output",
    "rule": "Astra’s threshold alone",
    "000": "Wiring, all weights fresh",
    "001": "Steering",
    "010": "Throttle",
    "011": "Throttle + steering",
    "100": "Lander",
    "101": "Lander + steering",
    "110": "Lander + throttle",
    "111": "All three",
}


def read(path):
    return json.loads(path.read_text())


def interval(x, digits=0):
    rng = np.random.default_rng(902048)
    draws = rng.integers(len(x), size=(20000, len(x)))
    lo, hi = np.quantile(x[draws].mean(1), (0.025, 0.975))
    return f"{x.mean():+,.{digits}f} [{lo:+,.{digits}f}, {hi:+,.{digits}f}]"


def collect(folder):
    cfg = read(folder / "run.json")
    with np.load(folder / "measurements.npz") as z:
        y = z["validation"].mean(-1)
        above = y >= cfg["target"]
        good = above[1:] & above[:-1]
        hit = good.any(0)
        np.testing.assert_equal(hit, z["qualified"])
        steps = np.where(hit, (good.argmax(0) + 1) * cfg["stride"], cfg["budget"])
        rows = {}
        for i, name in enumerate(cfg["arms"]):
            rows[name] = {
                "moves": steps[i],
                "hit": hit[i],
                "curve": y[:, i].T,
                **{k: z[k][i].mean(-1) for k in ("initial", "milestone", "final")},
                **{
                    k + "_pct": 100 * (z[k][i] == 12).mean(-1)
                    for k in ("initial", "milestone", "final")
                },
            }
    with (folder / "scores.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "arm",
                "seed",
                "moves",
                "qualified",
                "initial",
                "initial_completion_pct",
                "at_milestone",
                "milestone_completion_pct",
                "final",
                "final_completion_pct",
                *[f"validation_{t * cfg['stride']}" for t in range(len(y))],
            ]
        )
        for name, a in rows.items():
            for i, seed in enumerate(cfg["seeds"]):
                writer.writerow(
                    [
                        name,
                        seed,
                        *[
                            a[k][i]
                            for k in (
                                "moves",
                                "hit",
                                "initial",
                                "initial_pct",
                                "milestone",
                                "milestone_pct",
                                "final",
                                "final_pct",
                            )
                        ],
                        *a["curve"][i],
                    ]
                )
    return cfg, rows


def sleep(folder):
    cfg = read(folder / "sleep/run.json")
    sizes = cfg["raw_bytes"]
    landing = np.load(folder / "sleep/landings.npz")["data"]
    flights = np.load(folder / "sleep/flights.npz")["captures"]
    tiny = np.load(folder / "sleep/small.npz")
    metrics = []
    for name, li, f, size in [
        ("Original pilots", 0, flights[0], sizes["pilot"] + sizes["flight"]),
        ("Shared, new task only", 1, flights[1], sizes["shared"]),
        ("Shared, replay both", 2, flights[2], sizes["shared"]),
        (
            "Keep lander + separate 32-wide",
            0,
            flights[3],
            sizes["pilot"] + sizes["compact_flight"],
        ),
        (
            "Keep lander + separate 6-wide",
            0,
            tiny["captures"],
            sizes["pilot"] + int(tiny["raw_bytes"]),
        ),
        (
            "Keep lander + fixed rule",
            0,
            np.repeat(tiny["rule"], len(cfg["seeds"]), axis=0),
            sizes["pilot"] + 20,
        ),
    ]:
        metrics.append(
            {
                "method": name,
                "bytes": size,
                "return": landing[li, :, :, 0].mean(-1),
                "landed": landing[li, :, :, 2].mean(-1) * 100,
                "beacons": f.mean(-1),
                "complete": (f == 12).mean(-1) * 100,
            }
        )
    with (folder / "sleep/scores.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "strategy",
                "seed",
                "total_bytes",
                "lander_return",
                "landed_pct",
                "beacons",
                "course_complete_pct",
            ]
        )
        for a in metrics:
            for i, seed in enumerate(cfg["seeds"]):
                writer.writerow(
                    [
                        a["method"],
                        seed,
                        a["bytes"],
                        *[a[k][i] for k in ("return", "landed", "beacons", "complete")],
                    ]
                )
    return metrics


def figure(root, cfg, rows, retention):
    ink = "#122e34"
    soft = "#445f61"
    teal = "#00796d"
    orange = "#b14d0b"
    muted = "#747aa7"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": ink,
            "axes.labelcolor": soft,
            "xtick.color": soft,
            "ytick.color": soft,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), width_ratios=(1.25, 1))
    fig.subplots_adjust(left=0.062, right=0.97, top=0.72, bottom=0.19, wspace=0.29)
    fig.text(
        0.06,
        0.89,
        "Can a lander learn to fly a different way?",
        weight="bold",
        fontsize=22,
    )
    fig.text(
        0.06,
        0.824,
        "Tight course    /    12 paired pilots    /    Greedy actions    /    12 moving beacons per flight",
        color=soft,
        fontsize=11,
    )
    left, right = axes
    left.set_title(
        "A head start in flight training",
        loc="left",
        weight="bold",
        color=ink,
        fontsize=13,
        pad=15,
    )
    left.grid(axis="y", color="#dde8e5")
    left.axhline(10, color="#869e98", ls="--", lw=1.2)
    for a, color, label, style in [
        ("111", teal, "All three", "-"),
        ("000", muted, "Fresh weights in slots", "--"),
        ("scratch", orange, "Scratch PPO", "-"),
    ]:
        mean = rows[a]["curve"][:, :9].mean(0)
        sem = rows[a]["curve"][:, :9].std(0, ddof=1) / np.sqrt(len(cfg["seeds"]))
        x = np.arange(len(mean)) * cfg["stride"] / 1000
        left.plot(x, mean, color=color, label=label, marker="o", ms=4.5, lw=2, ls=style)
        left.fill_between(x, mean - sem, mean + sem, color=color, alpha=0.14, lw=0)
    left.set(
        xlim=(-1.2, 66.5),
        ylim=(-0.4, 12.6),
        yticks=[0, 3, 6, 9, 10, 12],
        xticks=[0, 16, 32, 48, 64],
    )
    left.set_xlabel("New training moves (thousands)", labelpad=8)
    left.legend(loc="lower right")
    left.tick_params(length=0, pad=4)
    right.set_title(
        "What the shared policy kept",
        loc="left",
        weight="bold",
        color=ink,
        fontsize=13,
        pad=15,
    )
    right.set(xlim=(0, 115), ylim=(-0.32, 3.02))
    right.set_xticks([])
    right.set_yticks([])
    for i, (m, title) in enumerate(
        zip(
            retention[:3],
            ["Original pilots", "Practice flight alone", "Replay both tasks"],
            strict=True,
        )
    ):
        y = 2.62 - i * 1.08
        right.text(0, y, title, weight="bold", fontsize=10.5)
        for j, (key, color) in enumerate([("landed", orange), ("complete", teal)]):
            value = m[key].mean()
            right.barh(y - 0.24 - 0.26 * j, value, height=0.17, color=color)
            right.text(
                max(value + 1, 1),
                y - 0.24 - 0.26 * j,
                f"{value:.2f}%",
                va="center",
                fontsize=9,
            )
    right.text(0, -0.54, "■  Landed", color=orange, weight="bold")
    right.text(37, -0.54, "■  Completed flight", color=teal, weight="bold")
    fig.text(
        0.06,
        0.035,
        "Left shows mean captures ± one standard error. Right uses 100 new landings and 512 new flights per seed after offline training.",
        fontsize=10,
        color=soft,
    )
    fig.savefig(root / "comparison.png", dpi=155)
    plt.close(fig)


def report(root):
    lines = [
        "# Transfer and retention measurements",
        "",
        "[Watch two pilots](explorer.html) · [Design and reproduction](DESIGN.md) · [Planner output](wiring.json)",
        "",
        "![Learning and retention on the tighter target](comparison.png)",
        "",
        "## Reusing old weights",
        "",
        "Training moves count the second successive check averaging at least 10 of 12 beacons. Checks run every 8,192 moves, beginning at zero, on 128 validation routes. An agent that starts above target still needs 8,192 moves to confirm. Initial, confirmation and final scores use the same separate 512 test routes. Each table averages 12 paired seeds. The names indicate which slots have trained weights. Other slots keep the planner’s wiring and fresh weights.",
        "",
    ]
    for folder, title, prefix in [
        (root, "Standard course, ±0.20", ""),
        (root / "precision", "Tight course, ±0.10", "precision/"),
    ]:
        cfg, rows = collect(folder)
        lines.extend(
            [
                f"### {title}",
                "",
                f"[All checkpoints by seed]({prefix}scores.csv) · [Run details]({prefix}run.json) · [CPU verification]({prefix}verify.json)",
                "",
                "| Initial policy | Before training / 12 | Completed at start | Moves to confirm | At confirmation / 12 | Final / 12 | Final completion |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, r in rows.items():
            lines.append(
                f"| {NAMES[name]} | {r['initial'].mean():.3f} | {r['initial_pct'].mean():.2f}% | {r['moves'].mean():,.0f} | {r['milestone'].mean():.3f} | {r['final'].mean():.3f} | {r['final_pct'].mean():.2f}% |"
            )
        all3 = rows["111"]
        lines.extend(
            [
                "",
                "| Reference | Moves saved by using three trained skills, 95% interval | Earlier / tied / later |",
                "|---|---:|---:|",
            ]
        )
        for name in ("scratch", "000", "010", "rule", "100"):
            dif = rows[name]["moves"] - all3["moves"]
            lines.append(
                f"| {NAMES[name]} | {interval(dif)} | {(dif > 0).sum()} / {(dif == 0).sum()} / {(dif < 0).sum()} |"
            )
        lines.extend(
            [
                "",
                f"All {sum(int(r['hit'].sum()) for r in rows.values())} qualifying runs counted above reached the target within {cfg['budget']:,} moves. The three-skill policy saved {1 - all3['moves'].mean() / rows['scratch']['moves'].mean():.1%} of new moves versus scratch. After the full budget, the completion difference for three skills minus scratch was {interval(all3['final_pct'] - rows['scratch']['final_pct'], 2)} percentage points.",
                "",
                f"The GPU batch took {cfg['seconds']:.1f} s including evaluations, with {cfg['train_seconds']:.1f} s for all training. Agents ran together. These are batch times. The one-off Astra call took {read(root / 'wiring.json')['invocation']['seconds']:.1f} s and the original pilot had already used 589,824 training actions.",
                "",
            ]
        )
    lines.extend(
        [
            "## Sharing two tasks after offline replay",
            "",
            "Each standard or tight flight teacher is the final three-skill policy. The replay test uses 100 fresh Box2D starts and 512 fresh routes per seed. A landing is the simulator’s positive terminal outcome. Flight completion requires all 12 beacons. The separate options reuse the original pilot unchanged. Bytes count float32 weights or five constants for the direct pulse rule. They exclude code, file headers, the original archive, training state and any task selector.",
            "",
        ]
    )
    for folder, title, prefix in [
        (root, "Standard course", ""),
        (root / "precision", "Tight course", "precision/"),
    ]:
        metrics = sleep(folder)
        lines.extend(
            [
                f"### {title}",
                "",
                f"[All paired scores]({prefix}sleep/scores.csv) · [Exported two-task agent]({prefix}sleep/agent.safetensors)",
                "",
                "| Serving arrangement | Total bytes | Lander return | Landed | Beacons / 12 | Finished course |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for a in metrics:
            lines.append(
                f"| {a['method']} | {a['bytes']:,} | {a['return'].mean():.1f} | {a['landed'].mean():.2f}% | {a['beacons'].mean():.3f} | {a['complete'].mean():.2f}% |"
            )
        x = metrics[2]
        lines.extend(
            [
                "",
                f"Replay minus original pilot in percentage points was {interval(x['landed'] - metrics[0]['landed'], 2)} for landings and {interval(x['complete'] - metrics[0]['complete'], 2)} for flight completion. Replay minus the separate 6-wide student for flight completion was {interval(x['complete'] - metrics[4]['complete'], 2)} points.",
                "",
            ]
        )
    lines.extend(
        [
            "Intervals use 20,000 paired bootstrap resamples of the 12 source seeds. They condition on fixed test routes, curriculum, prompt and single planner response. They exclude variation across new prompts, task families and experiment designs. The tight course and the 6-wide comparison were added after the initial results. The fixed rule is identical for every seed."
        ]
    )
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")
    figure(root, cfg, rows, metrics)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
