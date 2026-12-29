"""Rebuild the published figures and aggregate tables without training or GPU access."""

import argparse
import json
from pathlib import Path

from analysis_tables import (
    LABELS,
    PHASES,
    ROOT,
    STEP,
    avg,
    history_test,
    offline,
    online,
    paired_results,
    pick,
    read,
    write,
)


def chart(rows, path):
    body = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 576" role="img" aria-labelledby="title desc">',
        '<title id="title">Success on the locked room as practice accumulates</title>',
        '<desc id="desc">Two comparisons at equal total training cost, with a marker at the switch from lessons to the target. Scores are seed means at 32-update intervals.</desc>',
        '<rect width="980" height="576" rx="16" fill="#f6f8fb"/><g font-family="system-ui,sans-serif">',
    ]
    ink = "#152c43"
    grey = "#50647b"
    colors = {
        "full": "#007569",
        "empty": "#b7551e",
        "scratch": "#41577c",
        "restart": "#9763ab",
    }

    def label(x, y, s, size=15, fill=ink, weight=500, anchor="start"):
        body.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{s}</text>'
        )

    def line(x, y, x2, y2, c, width=1, pattern=""):
        body.append(
            f'<path d="M{x} {y} L{x2} {y2}" stroke="{c}" stroke-width="{width}" {pattern} />'
        )

    label(32, 44, "Does practicing with full hands help?", 27, ink, 720)
    label(
        32,
        73,
        "Success on 128 validation layouts. All groups have the same total action budget.",
        17,
        grey,
    )
    for x, arm in zip([34, 222, 434, 614], colors, strict=True):
        line(
            x,
            109,
            x + 28,
            109,
            colors[arm],
            4,
            'stroke-dasharray="5,4"' if arm == "restart" else "",
        )
        label(x + 37, 114, LABELS[arm], 16, colors[arm], 650)
    for i, (name, title) in enumerate(
        [
            ("main", "Initial study · 6 seeds"),
            ("confirmation", "Fresh maps · 12 new seeds"),
        ]
    ):
        x0 = 76 + i * 475
        y0 = 458
        label(x0, 158, title, 19, ink, 650)
        body.append(f'<rect x="{x0}" y="198" width="96" height="260" fill="#dfeae9"/>')
        label(x0 + 48, 186, "Lessons", 14, grey, 560, "middle")
        label(x0 + 244, 186, "Final game", 14, grey, 560, "middle")
        for tick in range(5):
            y = y0 - tick * 65
            line(x0, y, x0 + 384, y, "#cdd7e2")
            label(x0 - 10, y + 5, f"{tick * 25}%", 14, grey, 460, "end")
            label(x0 + tick * 96, y0 + 24, f"{tick * 128}", 14, grey, 460, "middle")
        line(x0 + 96, 198, x0 + 96, y0, "#88a2ab", 1.5, 'stroke-dasharray="5,4"')
        for arm in ("scratch", "restart", "empty", "full"):
            subset = [r for r in rows if r["phase"] == name and r["arm"] == arm]
            if not subset:
                continue
            points = []
            for t in range(0, 513, 32):
                x = x0 + 384 * t / 512
                y = y0 - 260 * avg([r for r in subset if r["updates"] == t], "success")
                points.append(f"{x:.1f},{y:.1f}")
            dash = 'stroke-dasharray="5,5"' if arm == "restart" else ""
            body.append(
                f'<polyline points="{" ".join(points)}" stroke="{colors[arm]}" stroke-width="3.2" stroke-linejoin="round" fill="none" {dash}/>'
            )
            for pt in points:
                x, y = pt.split(",")
                body.append(f'<circle cx="{x}" cy="{y}" r="2.6" fill="{colors[arm]}"/>')
    label(
        490,
        518,
        "Total PPO updates including lessons · 8,192 actions per update",
        16,
        ink,
        600,
        "middle",
    )
    label(
        490,
        550,
        "Shading marks preparation for the two hand conditions. Both scratch groups play the final game throughout.",
        15,
        grey,
        470,
        "middle",
    )
    path.write_text("\n".join(body + ["</g></svg>", ""]))


def render(root, out):
    out.mkdir(exist_ok=True, parents=True)
    t, c = online(root)
    s = offline(root, t)
    a = history_test(root, t)
    e = paired_results(t)
    for name, rows in (
        ("trials", t),
        ("curve", c),
        ("sleep", s),
        ("history", a),
        ("differences", e),
    ):
        write(out / (name + ".csv"), rows)
    chart(c, out / "learning.svg")
    lines = [
        "# Learning to make room for the next object",
        "",
        "[Overview](README.md) · [Plan](PLAN.md) · [Follow-up](FOLLOWUP.md) · [Individual runs](trials.csv) · [Learning curves](curve.csv) · [Differences](differences.csv) · [Reproduce](REPRODUCE.md)",
        "",
        "![Two comparisons with the preparation period shaded](learning.svg)",
        "",
        "A pass requires at least 80% success at two successive 128-map validation checks. We test every 32 PPO updates, recording the second check as the pass. Each update uses 8,192 actions. For the cost columns a miss is charged the full 512 updates. Everyone continues to the end for a separate 512-map test. Time is measured training wall time on the RTX 5090, with three policies training simultaneously. Each policy is charged the whole batch time to its check.",
        "",
        "The main comparison replaces 32 updates’ worth of empty-handed pickup practice with the same number of actions starting with an occupied pocket. Both groups spend 128 updates on lessons. Curve means integrate validation success from update 128 through 512 by the trapezoidal rule, including the score just before the switch. The other groups provide context over the same update range.",
        "",
    ]
    for phase, (seeds, arms) in PHASES.items():
        label = "Initial study" if phase == "main" else "Independent follow-up"
        lines += [
            f"## {label} · {len(seeds)} training seeds",
            "",
            "| Preparation | Passed | Charged updates | Total actions | Target actions | Training s | Curve mean | Final test | Greedy test |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for arm in arms:
            v = pick(t, phase, arm)
            lines.append(
                f"| {LABELS[arm]} | {sum(r['passed'] for r in v)}/{len(v)} | {avg(v, 'charged_updates'):.1f} | {avg(v, 'charged_actions'):,.0f} | {avg(v, 'charged_target'):,.0f} | {avg(v, 'charged_s'):.2f} | {avg(v, 'post128_auc'):.2%} | {avg(v, 'success'):.2%} | {avg(v, 'greedy'):.2%} |"
            )
        lines += [
            "",
            "The final test samples the policy. The greedy test always chooses the top action. Both use the same reserved starts. Shared preparation is charged again for the reset branch. Joint devotes three quarters of each update to the target.",
            "",
            "| Full hand minus Empty hand | Mean difference in percentage points | Paired 95% interval | Wins / losses / ties |",
            "|---|---:|---:|---:|",
        ]
        for metric, title in (
            ("at128", "Before target training"),
            ("post128_auc", "Average over the learning curve"),
            ("success", "Final test"),
        ):
            d = next(
                r
                for r in e
                if r["phase"] == phase
                and r["reference"] == "empty"
                and r["metric"] == metric
            )
            lines.append(
                f"| {title} | {d['mean']:+.2f} | [{d['low']:+.2f}, {d['high']:+.2f}] | {d['wins']} / {d['losses']} / {d['ties']} |"
            )
        lines += [
            "",
            "Intervals resample paired training seeds 10,000 times. They are conditional on the fixed layouts and sampled action noise. A comparison against scratch has no observed time ratio if scratch never passes.",
            "",
            "| Seed | Pass update, empty | Pass update, full | Test, empty | Test, full |",
            "|---:|---:|---:|---:|---:|",
        ]
        for left, right in zip(
            pick(t, phase, "empty"), pick(t, phase, "full"), strict=True
        ):
            lines.append(
                f"| {left['seed']} | {left['confirm_update'] or 'miss'} | {right['confirm_update'] or 'miss'} | {left['success']:.1%} | {right['success']:.1%} |"
            )
        lines += [
            "",
            "### How far did the agents get?",
            "",
            "These are percentages of final test episodes that reached each event. A pilot can drop the key on either side and can sometimes pick up the object from the doorway. The door stays unlocked after a successful opening.",
            "",
            "| Preparation | Got key | Opened door | Put key down after opening | Entered doorway | Reached far room | Got object |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for arm in arms:
            v = pick(t, phase, arm)
            lines.append(
                "| "
                + LABELS[arm]
                + " | "
                + " | ".join(
                    f"{avg(v, k):.1%}"
                    for k in ("key", "opened", "freed", "doorway", "crossed", "success")
                )
                + " |"
            )
        lines.append("")
    lines += [
        "## What did the pilots remember during play?",
        "",
        "We reloaded every final Full hand policy and verified intact success and episode length on the same layouts. We then cleared the GRU state each step, first retaining the last action input and then masking that too. The previous reward is already zero at all live decisions. This [exploratory intervention](history.csv) changes the network's inputs. A drop establishes reliance on history without identifying what the hidden state encodes.",
        "",
        "| Group | Intact | Clear hidden state | Also remove last action | Tried picking up with full pocket before dropping key, among wins |",
        "|---|---:|---:|---:|---:|",
    ]
    for phase in PHASES:
        group = [r for r in a if r["phase"] == phase]
        wins = sum(r["solved"] for r in group)
        lines.append(
            f"| {phase} | {avg(group, 'intact'):.2%} | {avg(group, 'no_hidden'):.2%} | {avg(group, 'no_history'):.2%} | {sum(r['tried_pickup_first'] for r in group) / wins:.2%} |"
        )
    lines += [
        "",
        "## Retaining old lessons",
        "",
        "The three old tasks are Unlock, Collect and Exchange. For comparison the table also includes unschooled groups. Each cell reports success at update 128 and at 512 on the same 512 test layouts per drill. Movement has a separate 16-pose test in [the raw table](trials.csv).",
        "",
        "| Initial study | Unlock | Collect | Exchange |",
        "|---|---:|---:|---:|",
    ]
    for arm in PHASES["main"][1]:
        base = pick(t, "main", arm)
        lines.append(
            "| "
            + LABELS[arm]
            + " | "
            + " | ".join(
                f"{avg(base, 'before_' + k):.1%} → {avg(base, k):.1%}"
                for k in ("unlock", "collect", "exchange")
            )
            + " |"
        )
    f = pick(t, "main", "full")
    lines += [
        "",
        "## Offline sleep",
        "",
        "All six Full hand models count, including unsuccessful teachers. The old teachers are their preparation checkpoints. The target teachers are their final checkpoints. These teachers produced the stored answers before rehearsal. The student gets 32-step sequences, with 62 bytes per recorded decision. Each update uses 32 sequences. Smaller books are repeated more often. Times are per three-student GPU batch, excluding setup, note collection and tests. [Individual sleep runs](sleep.csv) include every checkpoint.",
        "",
        "| Starting point | Stored decisions | Note bytes | Offline updates | Prior lessons | Target test | Training s |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Unchanged | 0 | 0 | 0 | {avg(f, 'old'):.2%} | {avg(f, 'success'):.2%} | 0 |",
    ]
    for n in (256, 2048, 8192):
        for k in (64, 256, 512):
            for h in ("return", "fresh"):
                v = [
                    r
                    for r in s
                    if r["history"] == h and r["notes"] == n and r["steps"] == k
                ]
                assert len(v) == 6
                lines.append(
                    f"| {h.title()} | {n:,} | {n * 62:,} | {k} | {avg(v, 'old'):.2%} | {avg(v, 'success'):.2%} | {avg(v, 'train_s'):.3f} |"
                )
    lines += [
        "",
        "### Where did the retention change come from?",
        "",
        "Old lesson mean on each training seed. The sleep column uses 256 saved decisions and 512 offline updates. The last two columns show performance on the combined game.",
        "",
        "| Pilot | Before target | After target | After sleep | Target before sleep | Target after sleep |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in f:
        v = next(
            x
            for x in s
            if x["seed"] == r["seed"]
            and x["notes"] == 256
            and x["history"] == "return"
            and x["steps"] == 512
        )
        lines.append(
            f"| {r['seed']} | {r['before_old']:.2%} | {r['old']:.2%} | {v['old']:.2%} | {r['success']:.2%} | {v['success']:.2%} |"
        )
    lines += [
        "",
        "## Resource accounting",
        "",
        "The convolutional encoder, GRU, actor and critic have 44,695 FP32 parameters (178,780 bytes). Removing the 65-parameter value output leaves 178,520 bytes for acting. File headers, optimizer state, live recurrent state and the training process add overhead. One hidden state uses 256 bytes. Storing both teachers separately would take 357,560 raw bytes including both value heads.",
        "",
        "The training table below counts each actual batch once. The reset branch reuses preparation. Timed optimizer updates include on-device simulation during PPO. The separate wall time for starting processes, building maps and setup is excluded. Timers use synchronized GPU results.",
        "",
        "| Phase | Training actions | PPO s | Scoring s | Checkpoint and score writes s | Setup or cache load s | Warmup s |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for phase in ("pilot", "main", "confirmation"):
        book = [
            r
            for file in (root / phase).glob("*/curve.json")
            for r in read(file)["rows"]
        ]
        setup = [read(file) for file in (root / phase).glob("setup-*.json")]
        actions = sum(r["train_s"] > 0 for r in book) * STEP * 3 * 32
        lines.append(
            f"| {phase} | {actions:,} | {sum(r['train_s'] for r in book):.2f} | {sum(r['val_s'] + r['extra_eval_s'] for r in book):.2f} | {sum(r['save_s'] for r in book):.2f} | {sum(r['compile_s'] for r in setup):.2f} | {sum(r['warm_training_s'] + r['warm_eval_s'] for r in setup):.2f} |"
        )
    mem = [read(root / "sleep" / str(b) / "memory.json") for b in (301, 304)]
    lines += [
        "",
        f"Generating all sleep notes used 8,192 additional training-map actions per pilot and {sum(b['collection_s'] for b in mem):.3f} seconds for six. The 256-note result takes its prefix from this larger pool. Offline updates use zero new simulator actions. No test example enters training or the notebooks.",
        "",
        "The [cold benchmark](results/pilot/throughput.json) records the first PPO compilation separately. Subsequent runs used a compilation cache. All validation and final test scores are in [the saved results](results/).",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    data = read(root / "probe/traces.json")
    template = (ROOT / "viewer.html").read_text()
    (out / "explorer.html").write_text(
        template.replace("/*TRACES*/{}", json.dumps(data, separators=(",", ":")))
    )
    print(
        f"{len(t)} online policies, {len(c)} curve points, {len(s)} sleep evaluations, {len(a)} paired memory tests"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    render(args.root, args.out)
