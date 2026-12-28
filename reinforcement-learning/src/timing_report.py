"""Compute cost and held-out quality for scratch, reuse and offline replay."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from relay_report import interval

ROOT = Path(__file__).resolve().parents[1]
SIZES = (91156, 20500)


def threshold(curve, target):
    """Select the confirmation check, counting misses at their full cost."""
    good = curve[:, 1] >= target
    found = np.flatnonzero(good[1:] & good[:-1])
    idx = found[0] + 1 if len(found) else -1
    return curve[idx, 0], curve[idx, 2], bool(len(found))


def sensitivity(root, cfg):
    lines = [
        "## What happens at stricter targets?",
        "",
        "These additional targets were chosen after seeing early results. Each uses two successive validation scores, before sleep. Costs include the entire 262,144-action budget for each pilot that missed. Lower capped costs can conceal failures, so read them with the qualification counts.",
        "",
        "| Mean beacons required | Scratch qualified | Transfer qualified | Scratch actions | Transfer actions | Scratch s | Transfer s | Seconds saved by transfer, 95% interval |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    curves = []
    for seed in cfg["seeds"]:
        with np.load(root / f"timing-{seed}.npz") as d:
            curves.append([d[arm + "_curve"] for arm in cfg["arms"]])
    for target in (10, 11, 11.5, 11.9):
        scratch, transfer = np.array(
            [[threshold(c, target) for c in pair] for pair in curves]
        ).transpose(1, 2, 0)
        a, t, q = scratch
        b, u, r = transfer
        lines.append(
            f"| {target} | {int(q.sum())}/12 | {int(r.sum())}/12 | {a.mean():,.0f} | {b.mean():,.0f} | {t.mean():.3f} | {u.mean():.3f} | {interval(t - u, 3)} |"
        )
    return [*lines, ""]


def load_runs(root):
    cfg = json.loads((root / "protocol.json").read_text())
    with np.load(root / "landings.npz") as d:
        land = dict(d)
    np.testing.assert_array_equal(land["seeds"], cfg["seeds"])
    records = []
    for i, seed in enumerate(cfg["seeds"]):
        with np.load(root / f"timing-{seed}.npz") as data:
            for j, stage in enumerate(cfg["stages"]):
                for arm in cfg["arms"]:
                    curve = data[f"{arm}_curve"]
                    index = int(data[f"{arm}_index"])
                    assert index >= 1 and np.all(curve[index - 1 : index + 1, 1] >= 10)
                    assert not np.any(
                        (curve[: index - 1, 1] >= 10) & (curve[1:index, 1] >= 10)
                    )
                    steps, _, ppo, wall = curve[index if j == 0 else -1]
                    updates = int(steps) // cfg["batch"]
                    for k, offline in enumerate(
                        [0] + (cfg["snapshots"] if arm == "111" else [])
                    ):
                        s = data[f"{stage}_sleep"][k - 1] if offline else 0.0
                        test = (
                            data[f"{stage}_test"][k - 1]
                            if offline
                            else data[f"{arm}_test"][j]
                        )
                        landing = (
                            land["sleep"][i, j, k - 1]
                            if offline
                            else land["original"][i]
                        )
                        name = ("Scratch" if arm == "scratch" else "Transfer") + (
                            f" + {offline:,}" if offline else ""
                        )
                        records.append(
                            {
                                "stage": stage,
                                "seed": seed,
                                "method": name,
                                "flight_actions": int(steps),
                                "ppo_updates": updates,
                                "ppo_optimizer_steps": updates
                                * cfg["epochs"]
                                * cfg["batch"]
                                // cfg["mini"],
                                "sleep_updates": offline,
                                "synthetic_states": 2
                                * offline
                                * cfg["offline_per_task"],
                                "ppo_seconds": ppo,
                                "sleep_seconds": s,
                                "total_seconds": ppo + s,
                                "with_ppo_checks_s": wall + s,
                                "setup_s": data[f"{arm}_setup"].item(),
                                "beacons": test.mean(),
                                "completion_pct": 100 * (test == 12).mean(),
                                "landing_pct": 100 * landing[:, 2].mean(),
                                "weights_bytes": SIZES[bool(offline)],
                            }
                        )
    with (root / "scores.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    rows = {}
    for row in records:
        entry = rows.setdefault(row["stage"], {}).setdefault(row["method"], {})
        for key, value in row.items():
            if key not in ("stage", "method"):
                entry.setdefault(key, []).append(value)
    for stage in rows.values():
        for r in stage.values():
            for key, values in r.items():
                r[key] = np.array(values)
    return cfg, rows, land


def plot(root, cfg, rows):
    ink = "#182d40"
    teal = "#047671"
    replay = "#b24f23"
    muted = "#496174"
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
        }
    ):
        fig, axes = plt.subplots(
            2, 2, figsize=(12.8, 8.3), gridspec_kw={"width_ratios": [1.45, 1]}
        )
        fig.subplots_adjust(
            left=0.18, right=0.97, top=0.81, bottom=0.125, wspace=0.23, hspace=0.48
        )
        fig.text(
            0.038,
            0.926,
            "How long does it take to add a second skill?",
            size=21,
            weight="bold",
        )
        fig.text(
            0.04,
            0.878,
            f"Tight Drift Relay    /    {cfg['hardware']}    /    One pilot at a time    /    12 paired seeds",
            color=muted,
            size=11,
        )
        for j, (stage, title) in enumerate(
            zip(
                rows.values(),
                ("Stop PPO when the pilot qualifies", "Use all 262,144 flight actions"),
                strict=True,
            )
        ):
            left, right = axes[j]
            names = list(stage)
            batch = list(stage.values())
            y = np.arange(len(batch))
            ppo = np.array([r["ppo_seconds"].mean() for r in batch])
            extra = np.array([r["sleep_seconds"].mean() for r in batch])
            left.set_title(title, loc="left", weight="bold", size=12, pad=10)
            left.barh(y, ppo, height=0.56, color=teal)
            left.barh(y, extra, left=ppo, height=0.56, color=replay)
            for k, x in enumerate(ppo + extra):
                left.text(
                    x + 0.015 * max(ppo + extra),
                    k,
                    f"{x:.2f} s",
                    va="center",
                    weight="bold",
                )
            left.set_yticks(y, [n.replace(" + ", " + sleep ") for n in names])
            left.tick_params(axis="y", length=0, pad=8)
            left.set_xlim(0, max(ppo + extra) * 1.23)
            right.set_title(
                "Held-out task success", loc="left", weight="bold", size=12, pad=10
            )
            right.set_xlim(-3, 105)
            right.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
            right.set_yticks([])
            for k, r in enumerate(batch):
                a, b = r["completion_pct"].mean(), r["landing_pct"].mean()
                right.plot([a, b], [k, k], c="#b9ced4", lw=1.6, zorder=2)
                right.scatter([a], [k], s=65, c=teal, zorder=3)
                right.scatter(
                    [b],
                    [k],
                    s=55,
                    marker="D",
                    facecolor="white",
                    edgecolor=ink,
                    linewidth=1.6,
                    zorder=4,
                )
            for ax in (left, right):
                ax.set_ylim(len(names) - 0.45, -0.55)
                ax.set_axisbelow(True)
                ax.grid(axis="x", color="#e4ebed")
        fig.text(0.18, 0.062, "■  Flight PPO", color=teal, weight="bold")
        fig.text(0.301, 0.062, "■  Sleep", color=replay, weight="bold")
        fig.text(0.655, 0.062, "●  All 12 beacons", color=teal, weight="bold")
        fig.text(0.811, 0.062, "◇  Successful landing", color=ink, weight="bold")
        fig.text(
            0.18,
            0.022,
            "Times exclude source training, planning, setup and evaluation. Sleep counts offline optimizer steps. The two panels use different time scales.",
            color=muted,
            size=9,
        )
        fig.savefig(root / "comparison.png", dpi=160)
        plt.close(fig)


def source_times(cfg):
    values = {}
    for arm in ("scratch", "skills"):
        sample = []
        for s in cfg["seeds"]:
            with np.load(ROOT / f"lander/{arm}/{arm}-{s}/scores.npz") as d:
                sample.append(d["seconds"][-1])
        values[arm] = np.mean(sample)
    return values


def report(root):
    cfg, rows, land = load_runs(root)
    plot(root, cfg, rows)
    cost = source_times(cfg)
    lines = [
        "# The cost of adding a flying task",
        "",
        "[Study design](DESIGN.md) · [Each seed and method](scores.csv) · [Run configuration](protocol.json)",
        "",
        "![Training time and success on both tasks](comparison.png)",
        "",
        f"Each row averages 12 single-agent runs on {cfg['hardware']}. Scratch learns a new flight policy and keeps the same original landing pilot available. Transfer starts the flight policy from the planner’s three trained networks. Sleep copies both teachers into one smaller network after PPO. Each row uses the same 512 new routes and 100 new landing starts per seed.",
        "",
        "## Cost after the old pilot is available",
        "",
        "PPO uses 2,048 flight actions per update, with 20 optimizer steps per update. Sleep uses one optimizer step per batch of 256 synthetic states per task. No simulator actions are added by sleep. Times in seconds include training. The checks column adds flight setup and validation through the selected checkpoint.",
        "",
    ]
    for j, (key, group) in enumerate(rows.items()):
        lines += [
            "### " + ("At confirmation" if j == 0 else "After the full flight budget"),
            "",
            "| Method and sleep updates | Flight actions | PPO updates | PPO optimizer steps | PPO s | Sleep s | Total s | With checks s | Beacons / 12 | Finished | Landed |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, item in group.items():
            m = {k: v.mean() for k, v in item.items()}
            lines.append(
                f"| {name} | {m['flight_actions']:,.0f} | {m['ppo_updates']:.2f} | {m['ppo_optimizer_steps']:,.1f} | {m['ppo_seconds']:.3f} | {m['sleep_seconds']:.3f} | {m['total_seconds']:.3f} | {m['with_ppo_checks_s']:.3f} | {m['beacons']:.3f} | {m['completion_pct']:.2f}% | {m['landing_pct']:.2f}% |"
            )
        a = group["Scratch"]
        b = group["Transfer"]
        if j == 0:
            lines += [
                "",
                f"Before sleep the ratio of mean training times was {a['total_seconds'].mean() / b['total_seconds'].mean():.2f}×. Transfer saved {1 - b['flight_actions'].mean() / a['flight_actions'].mean():.1%} of new flight actions. All pilots qualified. The confirmation rule uses validation performance before sleep. Shorter sleep checkpoints can fall below the target.",
                "",
            ]
        lines += [
            "",
            "| Comparison to scratch | Seconds saved | Flight completion change, percentage points | Landing change, percentage points |",
            "|---|---:|---:|---:|",
        ]
        for name, item in list(group.items())[1:]:
            lines.append(
                f"| {name} | {interval(a['total_seconds'] - item['total_seconds'], 3)} | {interval(item['completion_pct'] - a['completion_pct'], 2)} | {interval(item['landing_pct'] - a['landing_pct'], 2)} |"
            )
        lines += [""]
    lines += sensitivity(root, cfg)
    lines += [
        "## What if we start with no pilots?",
        "",
        "The actual transfer source completed all 589,824 actions, including both lessons. Adding only its time to first qualification would undercount the work. The following are accounting estimates. They add the original CPU training times from 12 parallel workers to the new single-pilot GPU times. They exclude both one-time planning calls. The flight-only row solves just one task.",
        "",
        "| Requested skills at the flight confirmation checkpoint | Source actions | New actions | Total actions | Total PPO updates | Offline updates | Training seconds | Landed | Finished flight |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, method, source in [
        ("Flight only", "Scratch", None),
        ("Two independent scratch agents", "Scratch", "scratch"),
        ("Landing curriculum and transfer", "Transfer", "skills"),
        ("Transfer and shared sleep", "Transfer + 3,072", "skills"),
    ]:
        row = rows["confirmed"][method]
        initial = {"scratch": 144, "skills": 168, None: 0}[source]
        landing = (
            "—"
            if source is None
            else f"{land['scratch' if source == 'scratch' else 'original'][:, :, 2].mean():.2%}"
        )
        if row["sleep_updates"][0]:
            landing = f"{row['landing_pct'].mean():.2f}%"
        actions = 589824 if source else 0
        new = row["flight_actions"].mean()
        lines.append(
            f"| {name} | {actions:,} | {new:,.0f} | {actions + new:,.0f} | {initial + row['ppo_updates'].mean():.2f} | {row['sleep_updates'][0]:,} | {cost.get(source, 0) + row['total_seconds'].mean():.2f} | {landing} | {row['completion_pct'].mean():.2f}% |"
        )
    lines += [
        "",
        f"Scratch landing used {cost['scratch']:.2f} s. The curriculum pilot used {cost['skills']:.2f} s, with 48 lesson updates and 120 full-task updates. The saved lesson design took 261.64 s to generate and the saved flight wiring took 430.81 s. Generating both once adds 692.45 s. The timing runs reuse them.",
        "",
        "Two separate policies contain 91,156 bytes of float32 weights. Sleep uses 20,500 bytes and the full schedule processes 1,572,864 synthetic states per pilot. An earlier [separate 6-wide distilled pilot](../relay/REPORT.md) plus the lander used 20,396 bytes. File headers, code and archives are excluded.",
        "",
        "Intervals use 20,000 paired resamples of the 12 training seeds. They condition on the environments, test starts, planner and machine. Wall time also depends on system load. These runs measure the price of retaining a second skill. Learning speed on a third task remains open.",
        "",
    ]
    (root / "REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    report(p.parse_args().folder)
