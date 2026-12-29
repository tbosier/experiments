"""Rebuild all figures and tables from saved outcomes. No models or simulator needed."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

from child_mixed_report import report as mixed_report

matplotlib.use("Agg")
import matplotlib.pyplot as plt

N = 10
INK = "#1c3246"
GRAY = "#527081"
TEAL = "#007467"
RUST = "#b75029"
BLUE = "#4058a3"
LABEL = {
    "scratch": "Start over",
    "continuous": "Keep learning",
    "walk": "Walking only",
    "child": "Childhood",
    "library": "Childhood + library",
    "sleep": "Childhood + library + sleep",
    "restart": "Restart from childhood",
    "replay": "Childhood + sleep",
}
PRACTICE = {
    "continuous": "Uninterrupted PPO",
    "practice": "Practice only",
    "replay1": "Replay 1",
    "replay4": "Replay 4",
    "replay16": "Replay 16",
    "replay64": "Replay 64",
    "late": "All 64 at end",
    "copy4": "Copy 4",
    "copy16": "Copy 16",
    "copy64": "Copy 64",
}


def read(path):
    with np.load(path) as d:
        return {k: v.astype(float) if v.dtype.kind == "f" else v for k, v in d.items()}


def settings(folder):
    return json.loads((folder / "config.json").read_text())


def csv_out(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerows(rows)


def interval(x, units=False):
    x = np.asarray(x).reshape(-1)
    rng = np.random.default_rng(742613)
    draws = rng.choice(x, (10000, len(x))).mean(1)
    a, b = np.quantile(draws, [0.025, 0.975])
    return (
        f"{x.mean():+,.0f} [{a:+,.0f}, {b:+,.0f}]"
        if units
        else f"{x.mean():+.2f} [{a:+.2f}, {b:+.2f}]"
    )


def paired(rows, units=False):
    return interval(np.asarray(rows).reshape(-1, N).mean(1), units)


def config_check(folder, methods, prefix=""):
    order = read(folder / "schedule.npz")["order"]
    blocks = order.reshape(-1, N, N)
    for axis in (1, 2):
        assert (
            np.sort(blocks, axis) == np.arange(N).reshape(1, N, 1)
            if axis == 1
            else np.sort(blocks, axis) == np.arange(N)
        ).all()
    results = {name: read(folder / f"{prefix}{name}.npz") for name in methods}
    for z in results.values():
        r = z["summary"]
        assert np.isfinite(r).all() and r.shape[:2] == order.shape
        assert np.allclose(r[:, :, 6], z["retention"].diagonal(axis1=1, axis2=2))
        assert np.allclose(r[:, -1, 8], z["retention"][:, -1].mean(1))
    return results


def title(text, subtitle):
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 5.35))
    fig.subplots_adjust(left=0.06, right=0.975, top=0.747, bottom=0.2, wspace=0.22)
    fig.text(0.023, 0.912, text, color=INK, weight="bold", fontsize=18)
    fig.text(0.023, 0.848, subtitle, color=GRAY, fontsize=10.7)
    for ax in axs:
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=GRAY, length=0, pad=6)
        ax.grid(axis="y", color="#dce6ea")
    return fig, *axs


def finish(fig, out, text):
    fig.text(0.023, 0.03, text, fontsize=9, color=GRAY)
    fig.savefig(out, dpi=155, facecolor="white")
    plt.close(fig)


def plot_confirm(out, series, cfg):
    fig, a, b = title(
        "What did childhood buy?",
        "Ten towns in balanced orders    /    New local rules    /    One shared policy at the end",
    )
    a.set_title(
        "PPO updates to reach 80% success", loc="left", color=INK, pad=12, weight="bold"
    )
    b.set_title(
        "Success on all towns learned so far",
        loc="left",
        color=INK,
        pad=12,
        weight="bold",
    )
    for k, color, marker in (
        ("scratch", GRAY, "."),
        ("continuous", BLUE, "s"),
        ("child", RUST, "o"),
        ("replay", TEAL, "D"),
    ):
        z = series[k]["summary"]
        for ax, col, factor in ((a, 1, 1), (b, 8, 100)):
            val = z[:, :, col].reshape(-1, N, N).mean(1) * factor
            line = val.mean(0)
            err = 1.96 * val.std(0, ddof=1) / np.sqrt(len(val))
            steps = np.arange(1, N + 1)
            ax.plot(
                steps,
                line,
                marker=marker,
                markersize=4,
                lw=2.1,
                color=color,
                label=LABEL[k],
            )
            ax.fill_between(steps, line - err, line + err, color=color, alpha=0.10)
    for ax in (a, b):
        ax.set_xticks(range(1, N + 1))
        ax.set_xlabel("Town number", color=GRAY, labelpad=6)
    a.set_ylim(0, 17)
    b.set_ylim(0, 105)
    b.yaxis.set_major_formatter("{x:.0f}%")
    fig.legend(
        *a.get_legend_handles_labels(),
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.054),
        frameon=False,
        fontsize=9,
    )
    finish(
        fig,
        out / "comparison.png",
        f"Each line averages {len(cfg['seeds'])} seed blocks with ten orders each. Bands show ±1.96 standard errors. The first chart excludes childhood. Start over uses its latest policy.",
    )


def confirm(out, rows, csvrows):
    d = out / "confirm"
    cfg = settings(d)
    c = settings(out)
    runs = config_check(d, cfg["methods"])
    plot_confirm(out, runs, cfg)
    actions = {}
    current = {}
    rows += [
        "## Short childhood on new seeds",
        "",
        f"The shorter curriculum came from the timing sweep below. These are fresh results on {len(cfg['seeds'])} seeds, ten rotations of each order and ten towns per rotation. Every town requires at least one PPO update even if an untrained guess qualifies. A miss counts at the {c['cap']}-update limit. All success columns use held-out trips except the validation qualification rate.",
        "",
        "| Start and update rule | Prep actions | Town actions | Total actions | Total PPO updates | Offline steps | Qualified | Just learned | All ten at end |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    next_rows = []
    for name, z in runs.items():
        r = z["summary"]
        prep = 0 if name in ("scratch", "continuous") else cfg["prep"]
        cost = prep * 3 * c["lanes"]
        nights = N * c["night"] if name == "replay" else 0
        live = r[:, :, 2].sum(1)
        actions[name] = live + cost
        current[name] = r[:, -1, 8]
        steps = r[:, :, 1].sum(1).mean() + prep
        # Every validation has 256 independent episodes, including check zero.
        horizon = live * 0 + sum((7 + int(4 in p)) for p in c["towns"])
        checked = live / c["lanes"] * c["valid"] + horizon * c["valid"]
        rows.append(
            f"| {LABEL[name]} | {cost:,} | {live.mean():,.0f} | {cost + live.mean():,.0f} | {steps:.2f} | {nights} | {r[:, :, 3].mean():.2%} | {r[:, :, 6].mean():.2%} | {current[name].mean():.2%} |"
        )
        next_rows.append(
            f"| {LABEL[name]} | {checked.mean():,.0f} | {(actions[name] + checked).mean():,.0f} | {r[:, 0, 1].mean():.2f} | {r[:, -1, 1].mean():.2f} | {paired(r[:, 0, 1] - r[:, -1, 1])} |"
        )
        for pos, part in enumerate(r.mean(0)):
            csvrows.append(["confirm", name, pos + 1, *part])
    rows += [
        "",
        "Each PPO update takes three optimizer steps, using 96 trips per town batch or 288 actions in a childhood batch. Just learned measures the new town after any sleep. All ten at end uses **only the last actor**, with no saved specialists or replay table. Starting over can keep all ten specialists and score the same as its just-learned column, using ten times the actor storage and the town identity to choose a file.",
        "",
        "| Method | Validation actions | Training + validation | Updates at town 1 | Updates at town 10 | Fewer at 10, 95% interval |",
        "|---|---:|---:|---:|---:|---:|",
        *next_rows,
        "",
        "Training cost counts experience used to update the policy. The separate validation budget counts all 256 trips per check from step zero through stopping, including any early checks that could not yet stop. These simulated checks can be expensive. Additional test and retention audits are diagnostic only.",
        "",
        "### Paired comparisons",
        "",
        "| Reference → alternative | Fewer training actions across ten | Final success change, percentage points |",
        "|---|---:|---:|",
    ]
    for a, b in (
        ("scratch", "replay"),
        ("continuous", "child"),
        ("walk", "child"),
        ("child", "replay"),
    ):
        rows.append(
            f"| {LABEL[a]} → {LABEL[b]} | {paired(actions[a] - actions[b], True)} | {paired(100 * (current[b] - current[a]))} |"
        )
    rows.extend(
        [
            "",
            "Intervals here and in the sleep study resample whole seed blocks 10,000 times, keeping paired conditions and all rotations together. They cover the sampled environment family. The timing runs use separate seeds.",
            "",
            "### Longer trip without local ferry rules",
            "",
            "Combine all five panels with a six-move route on a larger board. The agent never trains on this trip. It still receives a distinct prompt at each station. The score before town one measures what the lessons already taught.",
            "",
            "| Method | Before town 1 | After town 10 |",
            "|---|---:|---:|",
        ]
    )
    for k, z in runs.items():
        rows.append(
            f"| {LABEL[k]} | {z['before'][:, -1].mean():.2%} | {z['after'][:, -1].mean():.2%} |"
        )


def budget(out, rows):
    path = out / "budget"
    cfg = settings(path)
    parts = [read(path / f"{s}.npz") for s in cfg["seeds"]]
    raw = np.stack([x["record"] for x in parts])
    prep = np.stack([x["prep_s"] for x in parts])
    rows += [
        "",
        "## Single-agent time and curriculum length",
        "",
        f"Exploratory sweep on {len(parts)} fresh seeds on {cfg['device']}. One agent runs at a time with actual early exits, including lucky step-zero successes. Each row includes its own preparation time. There is no specialist library. Replay follows only towns with new training when an older teacher is available. All times in seconds are averages across the full ten-town run. They exclude cold starts, test audits and file I/O.",
        "",
        "| Method | Lesson updates | Training actions incl. prep | Prep s | Town PPO s | Sleep s | Training s | Incl. checks s | Qualified | All ten at end |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    logs = [
        [
            "seed",
            "method",
            "lesson_updates",
            "prep_s",
            "prep_actions",
            "town_number",
            "town",
            *cfg["columns"],
        ]
    ]
    names = {"scratch": "Start over", "carry": "Keep learning", "replay": "With replay"}
    for j, (method, length) in enumerate(cfg["conditions"]):
        cost = length * 3 * settings(out)["lanes"]
        z = raw[:, j]
        avg = z.mean(0)
        t0 = prep[:, j].mean()
        t, chk, n = avg[:, 8:11].sum(0)
        rows.append(
            f"| {names[method]} | {length} | {cost + avg[:, 1].sum():,.0f} | {t0:.3f} | {t:.3f} | {n:.3f} | {t + t0 + n:.3f} | {t + t0 + n + chk:.3f} | {avg[:, 3].mean():.1%} | {avg[-1, -1]:.2%} |"
        )
        for i, s in enumerate(cfg["seeds"]):
            for k, r in enumerate(z[i]):
                logs.append(
                    [
                        s,
                        method,
                        length,
                        prep[i, j],
                        cost,
                        k + 1,
                        parts[i]["order"][k],
                        *r,
                    ]
                )
    csv_out(path / "scores.csv", logs)


def main_series(out, rows, table):
    c = settings(out)
    rows += [
        "",
        "## Original seven comparisons",
        "",
        f"The initial run used {len(c['seeds'])} seeds, each with all ten cyclic rotations and {c['practice']} childhood updates for prepared agents. The memory versions save each specialist. On a new town they load the most recent policy with the most shared mechanics. Sleep also consolidates a mixture of previous policies into the new one. Restart from childhood starts each town with the same prepared weights.",
        "",
    ]
    for mode in c["modes"]:
        r = config_check(out, c["methods"], mode + "-")
        rows += [
            "### Stop at the first successful check"
            if mode == "early"
            else "### Same 32 updates for everyone",
            "",
            "The first successful state carries forward. A town can qualify before any updates."
            if mode == "early"
            else "Everybody trains through the cap and carries that final state forward. Updates to target measures the first qualifying checkpoint within each run.",
            "",
            "| Method | Training actions incl. prep | Updates to target per town | Entry success | Qualified | Just learned | All ten with last actor | Saved bytes |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, z in r.items():
            u = z["summary"]
            count = (
                0
                if name in ("scratch", "continuous")
                else 3 * c["lanes"] * c["practice"]
            )
            count += (
                u[:, :, 2].sum(1).mean()
                if mode == "early"
                else sum(7 + int(4 in t) for t in c["towns"]) * c["cap"] * c["lanes"]
            )
            rows.append(
                f"| {LABEL[name]} | {count:,.0f} | {u[:, :, 1].mean():.2f} | {u[:, :, 0].mean():.2%} | {u[:, :, 3].mean():.2%} | {u[:, :, 6].mean():.2%} | {u[:, -1, 8].mean():.2%} | {u[0, -1, -1]:,.0f} |"
            )
            for pos, part in enumerate(u.mean(0)):
                table.append([mode, name, pos + 1, *part])
        rows.append("")
    rows += [
        "Entry success uses the validation routes before any updates. Just learned uses held-out routes. Saved bytes include all policy tensors needed to keep separate versions where applicable and any accumulated replay table, excluding file headers, temporary optimizer state and study logs. The diagnostic network files store additional copies.",
        "",
    ]


def joint(out, rows):
    d = out / "combined"
    c = settings(d)
    a = read(d / "curves.npz")["scores"]
    avg = a.mean((2, 4))
    rows += [
        "## Can two lessons answer a single new question?",
        "",
        f"Show the permission statement and market numbers at the same time. Under AND, accept if permitted and affordable. Under XOR, accept if exactly one condition holds. The agent receives reward only for its chosen action. There are {sum(c['train'])} training pairs and {sum(c['test'])} held-out pairs. Each of four truth combinations has equal weight. Always answering no scores 75% on AND and 50% on XOR. Each update uses 96 questions.",
        "",
        "| Rule | Prior | Before | 1 update | 4 | 8 | 16 | 32 | 64 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    names = {
        "scratch": "Start over",
        "child": "128 mixed",
        "walk": "128 walking",
        "short": "16 mixed",
    }
    scores = [
        [
            "rule",
            "method",
            "updates",
            "accuracy",
            "false_false",
            "false_true",
            "true_false",
            "true_true",
        ]
    ]
    for i, rule in enumerate(c["rules"]):
        for j, name in enumerate(c["arms"]):
            u = avg[i, j]
            rows.append(
                f"| {rule.upper()} | {names[name]} | "
                + " | ".join(f"{u[k]:.2%}" for k in (0, 1, 4, 8, 16, 32, 64))
                + " |"
            )
            for step, parts in enumerate(a[i, j].mean(0)):
                scores.append([rule, name, step, parts.mean(), *parts])
    csv_out(d / "scores.csv", scores)
    rows += [
        "",
        f"At 64 updates the short childhood changed XOR accuracy by {interval(100 * (a[1, -1, :, -1] - a[1, 0, :, -1]).mean(1))} percentage points across {len(c['seeds'])} paired initializations on one fixed split. Transfer can help early and hurt later. This follow-up uses a single decision with different rules, so it tests how readily a policy adapts to a new relation between familiar inputs.",
        "",
    ]


def plot_sleep(out, c, data):
    fig, a, b = title(
        "Practice and sleep do different jobs",
        "Y is a new town. X is the previous town. Every score comes from new test trips without a teacher attached.",
    )
    a.set_title(
        "Learning Y from a frozen teacher", color=INK, weight="bold", loc="left", pad=12
    )
    b.set_title(
        "What survives 16 practice sessions?",
        color=INK,
        weight="bold",
        loc="left",
        pad=12,
    )
    for key, label, col in [
        ("alone", "Fresh student", GRAY),
        ("prior", "Knows X", BLUE),
        ("lessons", "Childhood + X", TEAL),
    ]:
        y = 100 * data[key]["dose"].mean(0)[:, 1]
        a.plot(c["doses"][:65], y[:65], color=col, lw=2.3, label=label)
    a.axhline(80, color=GRAY, ls=":", lw=1.1)
    a.set_xlabel("Offline optimizer steps", color=GRAY, labelpad=8)
    a.legend(frameon=False, loc="lower right", fontsize=9)
    m = data["lessons"]["after"].mean(1)
    ids = [
        c["conditions"].index(t)
        for t in ("continuous", "practice", "replay16", "late", "copy16")
    ]
    x = np.arange(len(ids))
    for z, shift, color, lb in [
        (0, -0.19, TEAL, "Old town X"),
        (1, 0.19, BLUE, "New town Y"),
    ]:
        bars = b.bar(x + shift, 100 * m[ids, -1, z], width=0.36, color=color, label=lb)
        b.bar_label(bars, fmt="%.1f", padding=2, fontsize=8.5, color=INK)
    b.set_ylim(80, 105)
    b.set_xticks(
        x,
        [
            "Continuous",
            "Practice\nonly",
            "Replay 16\neach time",
            "One sleep\nat end",
            "Copy 16\neach time",
        ],
        fontsize=8.7,
    )
    b.legend(
        frameon=False,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.32),
        fontsize=9,
    )
    a.set_ylim(0, 105)
    for ax in (a, b):
        ax.yaxis.set_major_formatter("{x:.0f}%")
    finish(
        fig,
        out / "practice.png",
        "The student on the left gets no new interactions. On the right, all agents start from childhood + X. The right axis starts at 80%.",
    )


def repetition(out):
    d = out / "repetition"
    c = settings(d)
    results = {s: read(d / f"{s}.npz") for s in c["starts"]}
    plot_sleep(out, c, results)
    head = {"alone": "No X", "prior": "X only", "lessons": "Childhood + X"}
    rows = [
        "# How much practice and sleep?",
        "",
        "[Design](DESIGN.md) · [Before and after each session](repetition/practice.csv) · [Every offline checkpoint](repetition/dose.csv) · [Main results](REPORT.md)",
        "",
        "![Integration and replay](practice.png)",
        "",
        f"Each comparison uses {len(c['seeds'])} new seeds, ten paired X and Y assignments per seed, and {c['test']} test trips per town. The childhood group takes 128 preparation updates. X gets 32 PPO updates when present. Each Y session is one PPO update from 96 fresh trips, with three optimizer steps. All 16 sessions use 1,536 trips. X and Y have overlapping mechanics but independent ferry rules. Every assessment uses one network with no external lookup.",
        "",
        "## How long to absorb an already trained skill?",
        "",
        "First a temporary copy practices Y for 16 uninterrupted PPO updates. Freeze it and give its behavior on visited observations to a student still at the starting point. If X was learned, give the student the X teacher too. In this section one sleep lasts up to 128 optimizer steps. The student gets no new actions or rewards. Crossing times use mean Y success, sampled at every step through 64, then at 96 and 128. A dash means the group never reached that score at a check.",
        "",
        "| Prior | First 80% | First 90% | First 95% | Teacher Y |",
        "|---|---:|---:|---:|---:|",
    ]
    dl = [["start", "offline_steps", "x", "y", "fraction_both_at_80"]]
    pl = [
        [
            "start",
            "condition",
            "session",
            "before_x",
            "before_y",
            "after_x",
            "after_y",
            "fraction_both_at_80",
        ]
    ]
    curve = []
    for key, z in results.items():
        avg = z["dose"].mean(0)
        thresholds = [
            next(
                (
                    i
                    for i, score in zip(c["doses"], avg[:, 1], strict=True)
                    if score >= goal
                ),
                "—",
            )
            for goal in (0.8, 0.9, 0.95)
        ]
        rows.append(
            f"| {head[key]} | "
            + " | ".join(map(str, thresholds))
            + f" | {z['after'][0, :, -1, 1].mean():.2%} |"
        )
        for k, (step, pair) in enumerate(zip(c["doses"], avg, strict=True)):
            dl.append(
                [
                    key,
                    step,
                    *pair,
                    (z["dose"][:, k].min(1) >= 0.8).mean() if key != "alone" else "",
                ]
            )
        curve.append(
            f"| {head[key]} | "
            + " | ".join(
                f"{avg[c['doses'].index(i), 1]:.2%}" for i in [0, 4, 8, 16, 32, 64, 128]
            )
            + " |"
        )
    rows += [
        "",
        "| Student on Y | Initially | 4 steps | 8 | 16 | 32 | 64 | 128 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *curve,
        "",
        "## Sleep between visits to Y",
        "",
        "Continuous keeps Adam running. Practice only resets it every session to match the sleep groups. Replay starts each night from the just-practiced policy. Copy starts from the previous student, so the only way today's practice survives is through imitation. Both use the latest Y teacher on encountered Y states plus the fixed X teacher if present. With no X, rehearsing the already identical current policy has no learning signal and is omitted. All 64 at end matches the total offline step count of Replay 4. The order of those steps changes the policies that generate future experience.",
        "",
        "Y columns show mean success after each indicated session. Both gives the fraction of runs scoring at least 80% in each town at session 16. Overnight measures mean change in Y across the 16 pairs of before and after scores, in percentage points. The full CSV includes all 16 pairs.",
        "",
    ]
    for key, z in results.items():
        rows += [
            f"### {head[key]}",
            "",
            "| Method | Y at 1 | Y at 2 | Y at 4 | Y at 8 | Y at 16 | X at 16 | Both | Overnight on Y |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for i, name in enumerate(c["conditions"]):
            v = z["after"][i]
            if not np.isfinite(v).all():
                assert key == "alone" and (name.startswith("replay") or name == "late")
                continue
            m = v.mean(0)
            both = (v.min(-1) >= 0.8).mean(0)
            for j, post in enumerate(m):
                pl.append(
                    [
                        key,
                        name,
                        j + 1,
                        *z["before"][i, :, j].mean(0),
                        *post,
                        both[j] if key != "alone" else "",
                    ]
                )
            old = f"{m[-1, 0]:.2%} | {both[-1]:.2%}" if key != "alone" else "— | —"
            rows.append(
                f"| {PRACTICE[name]} | "
                + " | ".join(f"{m[j - 1, 1]:.2%}" for j in (1, 2, 4, 8, 16))
                + f" | {old} | {100 * (v - z['before'][i])[:, :, 1].mean():+.2f} |"
            )
        rows += [""]
    rows += [
        "## Paired differences after childhood and X",
        "",
        "Positive numbers favor the second method. The 95% intervals resample seed blocks with all ten assignments kept together.",
        "",
        "| Reference → alternative | X change, points | Y change, points |",
        "|---|---:|---:|",
    ]
    for a, b in (
        ("practice", "replay16"),
        ("continuous", "replay16"),
        ("continuous", "copy16"),
        ("replay4", "late"),
        ("replay16", "replay64"),
    ):
        z = results["lessons"]["after"]
        diff = 100 * (
            z[c["conditions"].index(b), :, -1] - z[c["conditions"].index(a), :, -1]
        )
        rows.append(
            f"| {PRACTICE[a]} → {PRACTICE[b]} | {paired(diff[:, 0])} | {paired(diff[:, 1])} |"
        )
    csv_out(d / "dose.csv", dl)
    csv_out(d / "practice.csv", pl)
    (out / "PRACTICE.md").write_text("\n".join(rows) + "\n")


def report(out):
    rows = [
        "# Can an agent benefit from childhood?",
        "",
        "[Read the design](DESIGN.md) · [Practice and sleep](PRACTICE.md) · [All positions](scores.csv) · [Paired timing data](budget/scores.csv) · [Combined decisions](combined/scores.csv)",
        "",
        "![Learning and retention in ten towns](comparison.png)",
        "",
    ]
    table = [["run", "method", "position", *settings(out)["columns"]]]
    confirm(out, rows, table)
    budget(out, rows)
    main_series(out, rows, table)
    joint(out, rows)
    repetition(out)
    if (out / "mixed").is_dir():
        mixed_report(out / "mixed")
    csv_out(out / "scores.csv", table)
    (out / "REPORT.md").write_text("\n".join(rows).rstrip() + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    report(p.parse_args().out)
