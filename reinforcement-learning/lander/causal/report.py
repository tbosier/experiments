"""Main comparison, crossed training procedures and follow-up with new seeds."""

import argparse
import csv
from pathlib import Path

import design as d
import tables as t
import viewer
from tables import NAMES, avg, take


def markdown(sets, root):
    trials = sets["trials"]
    lesson = sets["drills"]
    fresh = sets["holdout"]
    diffs = sets["differences"]
    baseline = take(trials, arm="scratch")
    device = d.read(root / "env.json")["device"]
    origin = (
        "Scratch PPO was retrained with the same versions, GPU, seeds and initial weights."
        if d.baseline(root) == root / "baseline"
        else "Scratch PPO uses [saved trials](../return/) from another session with the same versions, GPU, seeds and initial weights."
    )
    lines = [
        "# Control lessons and action effects on LunarLander-v3",
        "",
        "![Comparison of learning time and transfer at two fixed lesson budgets](comparison.svg)",
        "",
        "## How long did training take?",
        "",
        "Six paired seeds. The first four rows compare starting from scratch with taking control lessons. The last two exchange methods between lessons and landing. Effect means PPO with the fitted engine-effect adjustment. The arrow points from the lesson algorithm to the LunarLander algorithm.",
        "",
        "| Method | Passed | Passed immediately | Lesson s | Landing s | Total training s | Speed vs scratch | Checks s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in d.ARMS:
        q = take(trials, arm=arm)
        lines.append(
            f"| {NAMES[arm]} | {sum(r['passed'] for r in q)}/6 | {sum(r['immediate'] for r in q)}/6 | {avg(q, 'prior_s'):.3f} | {avg(q, 'training_s'):.3f} | {avg(q, 'total_s'):.3f} | {avg(baseline, 'total_s') / avg(q, 'total_s'):.2f}× | {avg(q, 'validation_s'):.3f} |"
        )
    setup = d.read(root / "41/drill_plain/result.json")["capture_s"]
    lines += [
        "",
        f"Warm training on one {device}. Timing includes real Box2D simulation on a serial CPU worker, action sampling and neural updates. Lesson time includes fusing the two policies. The shared lesson graph setup took {setup:.2f} seconds. The original curriculum design call cost 261.64 seconds once. Neither is charged per pilot. Validation, diagnostic evaluations, process startup and saving are separate. {origin} Differences in system load can affect the clocks. Use actions as the primary comparison.",
        "",
        "| Method | Lesson updates | Landing updates | Fewer landing updates | Total updates | Landing actions | Total actions | Actions saved vs scratch |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in d.ARMS:
        q = take(trials, arm=arm)
        lines.append(
            f"| {NAMES[arm]} | {avg(q, 'prior_updates'):.0f} | {avg(q, 'updates'):.2f} | {avg(baseline, 'updates') - avg(q, 'updates'):.2f} | {avg(q, 'total_updates'):.2f} | {avg(q, 'actions'):,.0f} | {avg(q, 'total_actions'):,.0f} | {1 - avg(q, 'total_actions') / avg(baseline, 'total_actions'):.1%} |"
        )
    lines += [
        "",
        "Each specialist has 24 PPO updates of 2,048 actions. Each landing update uses 4,096 actions. Counts include failures at the 120-update cap. Landing actors all have 4,996 parameters or 19,984 bytes in FP32. The estimator is used only while learning.",
        "",
        "## Did the pilots land?",
        "",
        "Greedy policies must achieve a mean return of 200 on each of two 16-start validation sets. After selection we score 50 other starts per pilot. Landing success is a positive terminal reward. Passing a validation check does not guarantee every test flight lands.",
        "",
        "| Method | Held-out mean return | Held-out landings |",
        "|---|---:|---:|",
    ]
    for arm in d.ARMS:
        q = take(trials, arm=arm)
        lines.append(
            f"| {NAMES[arm]} | {avg(q, 'test_return'):.2f} | {avg(q, 'land'):.2%} |"
        )
    lines += [
        "",
        "### Landing updates by seed",
        "",
        "| Seed | " + " | ".join(NAMES.values()) + " |",
        "|---|" + ("---:|" * len(NAMES)),
    ]
    for seed in d.SEEDS:
        q = [take(trials, seed=seed, arm=arm)[0] for arm in d.ARMS]
        lines.append(
            f"| {seed} | "
            + " | ".join(
                str(r["updates"]) + ("" if r["passed"] else " (cap)") for r in q
            )
            + " |"
        )
    lines += [
        "",
        "### Differences between methods",
        "",
        "Subtract the second method from the first. Negative values mean less work. Intervals resample paired training seeds 20,000 times. Six pairs leave very wide uncertainty. The held-out starts are shared across pilots.",
        "",
        "| Comparison | Measure | Mean difference | 95% interval | Lower / tied / higher |",
        "|---|---|---:|---:|---:|",
    ]
    for arm, ref in [
        ("effect_effect", "plain_plain"),
        ("effect", "scratch"),
        ("plain_plain", "scratch"),
        ("plain_effect", "plain_plain"),
        ("effect_effect", "effect_plain"),
    ]:
        for key, measure, spec in [
            ("total_actions", "All actions", ",.0f"),
            ("total_s", "Training s", ".3f"),
        ]:
            r = take(diffs, arm=arm, ref=ref, metric=key, sample="all")[0]
            lines.append(
                f"| {NAMES[arm]} vs {NAMES[ref]} | {measure} | {r['difference']:{spec}} | [{r['low']:{spec}}, {r['high']:{spec}}] | {r['lower']} / {r['equal']} / {r['higher']} |"
            )
    lines += [
        "",
        "### What happens if we exclude failed pairs?",
        "",
        "Only include seeds where both the method and scratch PPO qualified. This comparison shows how much the averages depend on failures. Conditioning on success can bias the comparison, so the capped estimates above are primary.",
        "",
        "| Method | Pairs | Total actions | Scratch actions | Training s | Scratch s | Speed vs scratch |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in d.ARMS[1:4]:
        pair = take(diffs, arm=arm, ref="scratch", sample="joint_pass")
        if not pair:
            continue
        a = take(pair, metric="total_actions")[0]
        s = take(pair, metric="total_s")[0]
        lines.append(
            f"| {NAMES[arm]} | {a['n']} | {a['mean']:,.0f} | {a['baseline']:,.0f} | {s['mean']:.3f} | {s['baseline']:.3f} | {s['baseline'] / s['mean']:.2f}× |"
        )
    lines += [
        "",
        "## Did the controls become useful sooner?",
        "",
        "Time to reach 90% of each seed’s score improvement from its initial policy to its final ordinary specialist. Each check uses 1,024 simulated starts in the isolated lesson. Early scores can be very poor, making this relative threshold easy. Checks every four updates were planned. The finer exploratory replay matched every original checkpoint and evaluation exactly.",
        "",
        "| Skill | Learner | Planned updates | Finer updates | Finer seconds | Final mean lesson return |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for skill in t.LESSONS:
        for kind in d.LEARNERS:
            q = take(lesson, method=kind, skill=skill)
            fine = take(q, check="dense")
            lines.append(
                f"| {skill.title()} | {kind.title()} | {avg(take(q, check='planned'), 'updates'):.2f} | {avg(fine, 'updates'):.2f} | {avg(fine, 'seconds'):.3f} | {avg(fine, 'end'):.3f} |"
            )
    lines += [
        "",
        "### Estimated engine effects after one real update",
        "",
        "Contrast with coasting, averaged across both folds and six scratch effect pilots, in observation units per step. Estimates use airborne states close to upright. These are estimates from randomized actions, with no extra engine calls.",
        "",
        "| Action | Horizontal velocity | Vertical velocity | Angular velocity |",
        "|---|---:|---:|---:|",
    ]
    for action in (1, 2, 3):
        q = take(sets["responses"], task="landing", update=1, action=action)
        lines.append(
            f"| {action} | {avg(q, 'vx'):+.5f} | {avg(q, 'vy'):+.5f} | {avg(q, 'spin'):+.5f} |"
        )
    lines += [
        "",
        "## Additional test of earlier transfer",
        "",
        f"On the first six pairs, after 12 updates per specialist and before any landing training, ordinary pilots landed {avg(take(trials, arm='plain_plain'), 'half_land'):.2%} and effect pilots landed {avg(take(trials, arm='effect_effect'), 'half_land'):.2%}. We checked that early gap on 16 new pairs with 50 different real starts. These pilots received no landing updates. The times below are for training the two specialists alone.",
        "",
        "| Per skill | Learner | Combined updates | Actions | Seconds | Landed | Return |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for phase in ("half", "full"):
        for kind in d.LEARNERS:
            q = take(fresh, kind=kind, stage=phase)
            lines.append(
                f"| {q[0]['lesson_updates'] // 2} | {kind.title()} | {q[0]['lesson_updates']} | {q[0]['actions']:,} | {avg(q, 'training_s'):.3f} | {avg(q, 'land'):.2%} | {avg(q, 'test_return'):.2f} |"
            )
    lines.append("")
    for r in take(sets["holdout_differences"], metric="land"):
        lines.append(
            f"At {r['stage']} practice, effect minus plain was {r['difference'] * 100:+.2f} percentage points with a paired 95% interval of [{r['low'] * 100:+.2f}, {r['high'] * 100:+.2f}]."
        )
        lines.append("")
    lines += [
        "[Protocol](PLAN.md) · [Follow-up](HOLDOUT.md) · [Reproduction](REPRODUCE.md) · [Seeds](trials.csv) · [Contrasts](differences.csv) · [Control trials](drills.csv) · [Physical effects](responses.csv) · [New students](holdout.csv)",
        "",
    ]
    return "\n".join(lines)


def main(root, out):
    out.mkdir(exist_ok=True, parents=True)
    sets = t.data(root)
    sets["differences"] = list(t.differences(sets["trials"]))
    sets["holdout"] = t.fresh(root)
    sets["holdout_differences"] = list(t.early_delta(sets["holdout"]))
    for name, rows in sets.items():
        with (out / (name + ".csv")).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            for row in rows:
                w.writerow(
                    {
                        k: f"{v:.9f}" if isinstance(v, float) else v
                        for k, v in row.items()
                    }
                )
    (out / "REPORT.md").write_text(markdown(sets, root))
    (out / "comparison.svg").write_text(viewer.chart(sets))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=d.ROOT / "results")
    parser.add_argument("--out", type=Path, default=d.ROOT)
    args = parser.parse_args()
    main(args.root, args.out)
