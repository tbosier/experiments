"""Rebuild the study from raw, paired measurements. Requires NumPy only."""

import argparse
from pathlib import Path

import design as d
import numpy as np
from courses import MIN_INTERACTIONS, ROWS, TARGETS
from measure import ROOT, csv_out, extract, mean, paired, read, select

LABELS = {
    "scratch": "Scratch",
    "six": "6 drills",
    "twelve": "12 drills",
    "eighteen": "18 drills",
    "full": "24 drills",
    "repeat": "6 repeated",
    "increasing": "Increasing",
    "balanced": "Balanced",
}


def diagnostic(folder, scores):
    rows = []
    with np.load(folder / "context.npz") as z:
        assert tuple(z["games"]) == TARGETS and tuple(z["seeds"]) == d.SEEDS
        for i, s in enumerate(d.SEEDS):
            for j, t in enumerate(TARGETS):
                for k, n in enumerate(z["windows"]):
                    success = float((z["steps"][i, j, k] > 0).mean())
                    if n == 160:
                        assert (
                            success
                            == select(scores, arm="full", seed=s, game=t)[0]["zero"]
                        )
                    rows.append(
                        {
                            "seed": s,
                            "game": t,
                            "name": ROWS[t][0],
                            "window": int(n),
                            "success": success,
                        }
                    )
    return rows


def stream_table(data):
    scores = data["trials"]
    ref = {(r["seed"], r["game"]): r for r in select(scores, arm="full")}
    for arm in d.SEQUENCES:
        for pos in range(1, 10):
            rows = select(scores, arm=arm, position=pos)
            parents = [ref[(r["seed"], r["game"])] for r in rows]
            prev = select(data["retention"], arm=arm, position=pos)
            drills = select(data["drills"], arm=arm, position=pos)
            yield {
                "arm": arm,
                "position": pos,
                "third": (pos - 1) // 3 + 1,
                "zero": mean(rows, "zero"),
                "auc": mean(rows, "auc"),
                "cost": mean(rows, "charged"),
                "fork_cost": mean(parents, "charged"),
                "fork_zero": mean(parents, "zero"),
                "final": mean(rows, "final"),
                "drill_success": mean(drills, "success"),
                "prior": mean(prev, "retained") if prev else "",
                "change": mean(prev, "change") if prev else "",
            }


def summary(data):
    for arm in (*d.CONDITIONS, *d.SEQUENCES):
        group = select(data["trials"], arm=arm)
        p = group[0]["pre_updates"]
        prep = mean([r for r in group if r["position"] <= 1], "pre_seconds")
        actions = mean(group, "actions")
        yield {
            "arm": arm,
            "pre_updates": p,
            "pre_seconds": prep,
            "passed": sum(r["passed"] for r in group),
            "trials": len(group),
            "zero": mean(group, "zero"),
            "zero_over": sum(int(r["zero"] >= d.THRESHOLD) for r in group),
            "auc": mean(group, "auc"),
            "selected": mean(group, "selected"),
            "final": mean(group, "final"),
            "updates": mean(group, "charged"),
            "actions": actions,
            "seconds": mean(group, "seconds"),
            "nine_actions": (actions * 9 + p * d.ACTIONS)
            if arm in d.CONDITIONS
            else "",
            "nine_seconds": (mean(group, "seconds") * 9 + prep)
            if arm in d.CONDITIONS
            else "",
        }


def markdown(folder, data):
    s = data["summary"]
    trials = data["trials"]
    setup = read(next((folder / "main").glob("setup-*.json")))
    feasibility = read(folder / "solvability.json")
    n = setup["params"]
    full_pass = {
        (r["seed"], r["game"]): r for r in select(trials, arm="full", passed=1)
    }
    joint = [
        r
        for r in select(trials, arm="scratch", passed=1)
        if (r["seed"], r["game"]) in full_pass
    ]
    transferred = [full_pass[r["seed"], r["game"]] for r in joint]
    text = [
        "# Does a broader education make the next game cheaper?",
        "",
        (
            "Six paired initializations, nine previously untrained combinations, one fixed recurrent PPO architecture. "
            "Each cell averages over the same games. The [analysis plan](PLAN.md) was committed before the main runs. "
            "The history window experiment below was added separately."
        ),
        "",
        "![Success before playing each combination and cost during practice](learning.svg)",
        "",
        "## Give each student a separate copy for every game",
        "",
        (
            "The two groups at the bottom of the table spent exactly the same number of actions on preparation. "
            "The last one practiced the introductory six again, with matching optimizer restarts."
        ),
        "",
        "| Preparation | Before practice | Mean during practice | Passes | Updates charged | Game actions | Game time | At stop | At 160 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in s[:6]:
        text.append(
            f"| {LABELS[r['arm']]} | {r['zero']:.2%} | {r['auc']:.2%} | {r['passed']}/{r['trials']} | {r['updates']:.1f} | {r['actions']:,.0f} | {r['seconds']:.2f} s | {r['selected']:.2%} | {r['final']:.2%} |"
        )
    text += [
        "",
        (
            "The mean during practice is the area under the validation curve over all 160 updates, divided by 160. "
            "The before, stop and final scores use the same 256 held-out test layouts per game, separate from validation. Passing requires at least 80% on 96 validation layouts at two consecutive checks, spaced 16 updates apart. "
            "The first check is before any game practice. We charge through confirmation and charge all 160 updates for a miss. At stop includes those misses. "
            "Everyone continued to 160. The minimum charge is 16 updates even for an agent that already wins."
        ),
        "",
        (
            f"Before any game practice, the 24-drill students already scored at least 80% on {s[4]['zero_over']} of {s[4]['trials']} test sets. "
            f"An exploratory comparison restricted to the {len(joint)} seed and game pairs where both scratch and 24 drills passed gives "
            f"{mean(joint, 'charged'):.1f} versus {mean(transferred, 'charged'):.1f} updates "
            f"({mean(joint, 'seconds'):.2f} versus {mean(transferred, 'seconds'):.2f} s). "
            f"The prepared students started at {mean(transferred, 'zero'):.2%} on that subset. This comparison selects easier games and primarily measures confirmation."
        ),
        "",
        "### How consistent was the difference?",
        "",
        "| Difference in average success during practice | Percentage points | Paired 95% interval | Higher in |",
        "|---|---:|---:|---:|",
    ]
    for r in select(data["differences"], metric="auc"):
        count = sum(r[f"seed_{seed}"] > 0 for seed in d.SEEDS)
        text.append(
            f"| {LABELS[r['first']]} minus {LABELS[r['second']]} | {100 * r['difference']:+.2f} | {100 * r['lo']:+.2f} to {100 * r['hi']:+.2f} | {count}/6 seeds |"
        )
    text += [
        "",
        (
            "The first two contrasts are primary. Each seed contributes one difference averaged across the nine fixed games. Percentile intervals enumerate all 46,656 bootstrap resamples of six paired seed histories. "
            "The six seeds also cover six orders, one initialization per order. These intervals describe sensitivity across this small set of histories. They exclude uncertainty over new games or map banks."
        ),
        "",
        "### Count the cost of the education",
        "",
        "| Preparation | Lesson updates | Lesson actions | Lesson time | One game with lessons | Nine games with lessons | Nine games time |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in s[:6]:
        p = r["pre_updates"] * d.ACTIONS
        text.append(
            f"| {LABELS[r['arm']]} | {r['pre_updates']} | {p:,} | {r['pre_seconds']:.2f} s | {r['actions'] + p:,.0f} | {r['nine_actions']:,.0f} | {r['nine_seconds']:.2f} s |"
        )
    text += [
        "",
        (
            "This stopping calculation pays for one preparation and reuses its weights for nine independent adaptations. "
            "It does not yield one final network trained on all nine games. A lower capped cost can coexist with a lower pass rate. "
            "Timings measure synchronized training on the RTX 5090 with three independent students in parallel. "
            "They exclude initialization, compilation, warm-up, evaluation and I/O. Three students share a measured block time. A single student run alone could take a different time."
        ),
        "",
        "### What did each student know after class?",
        "",
        "| Lessons | Mean passed among taught | Mean passed among all 24 | Score on taught | Score on all 24 |",
        "|---|---:|---:|---:|---:|",
    ]
    for a in d.CONDITIONS[1:]:
        x = select(data["drills"], arm=a if a != "repeat" else "repeat4")
        taught = select(x, taught=1)
        text.append(
            f"| {LABELS[a]} | {sum(r['mastered'] for r in taught) / 6:.2f}/{len(taught) // 6} | {24 * mean(x, 'mastered'):.2f} | {mean(taught, 'success'):.2%} | {mean(x, 'success'):.2%} |"
        )
    text += [
        "",
        "A drill passes on at least 52 of 64 held-out starts. Every student takes all 24 quizzes, including ones it has yet to practice. The drills share mechanics. [Drill scores](drills.csv) include the seed and which exercises were assigned.",
        "",
        "### Which new combinations worked?",
        "",
        "| Game | Minimum interactions | Scratch passes | Scratch at 160 | 24 before practice | 24 passes | 24 at 160 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for t, m in zip(TARGETS, MIN_INTERACTIONS, strict=True):
        a, b = [select(trials, arm=arm, game=t) for arm in ("scratch", "full")]
        text.append(
            f"| {ROWS[t][0]} | {m} | {sum(r['passed'] for r in a)}/6 | {mean(a, 'final'):.2%} | {mean(b, 'zero'):.2%} | {sum(r['passed'] for r in b)}/6 | {mean(b, 'final'):.2%} |"
        )
    text += [
        "",
        "## Keep updating one network through nine games",
        "",
        (
            "Each sequence starts from the 24-drill checkpoint. The agent trains for 160 updates on every game, even after it passes. "
            "The independent fork starts the same game directly from that student's 24-drill checkpoint. "
            "Each game occurs twice in each third in the balanced order across six seeds. "
            "In increasing order each third has more required interactions, which may differ from empirical difficulty. "
            "These sequences share the same students and may share game order."
        ),
        "",
        "| Order | Positions | Before practice | Fork before | Updates charged | Fork updates | Mean during practice | Drill retention at end of third |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for a in d.SEQUENCES:
        for k in (1, 2, 3):
            r = select(data["stream"], arm=a, third=k)
            text.append(
                f"| {LABELS[a]} | {3 * k - 2}–{3 * k} | {mean(r, 'zero'):.2%} | {mean(r, 'fork_zero'):.2%} | {mean(r, 'cost'):.1f} | {mean(r, 'fork_cost'):.1f} | {mean(r, 'auc'):.2%} | {r[-1]['drill_success']:.2%} |"
            )
        earlier = select(data["retention"], arm=a, position=9)
        past = mean(earlier, "retained")
        last = select(trials, arm=a, position=9)
        all_nine = (8 * past + mean(last, "final")) / 9
        n_pass = sum(r["passed"] for r in select(trials, arm=a))
        text.append(f"| **{LABELS[a]} total** | 1–9 | | | | | {n_pass}/54 passed | |")
        text_after = (
            f"After the {LABELS[a].lower()} sequence the single final policy averaged **{all_nine:.2%}** on the nine games. "
            f"Its first eight games averaged {mean(earlier, 'initial'):.2%} just after learning them and {past:.2%} at the end. "
            f"The final policy passed {24 * mean(select(data['drills'], arm=a, position=9), 'mastered'):.1f} of 24 drills on average."
        )
        if a == d.SEQUENCES[0]:
            notes = [text_after]
        else:
            notes.append(text_after)
    for note in notes:
        text.extend(["", note])
    text += [
        "",
        (
            "The stream is a fixed-budget training run. The later checkpoints include the full cost of the earlier games. "
            "Adding these capped costs would give a misleading estimate for an early-stopping stream, because stopping early would change the weights passed forward."
        ),
        "",
        "## How much history does the trained agent use?",
        "",
        (
            "This exploratory test changes inference only. For each decision we reconstruct the GRU state from zero using the most recent observations and the previous action input associated with each. "
            "The action preceding the first observation in the window stays visible. Nothing is retrained. The full-history scores must reproduce the original pre-practice test. "
            "Shortening history can take the model outside its training distribution. A loss here does not establish the minimum memory required by another agent."
        ),
        "",
        "| Observation window | All games before practice | Locked parcel | Locked delivery |",
        "|---|---:|---:|---:|",
    ]
    for window in sorted({r["window"] for r in data["context"]}):
        r = select(data["context"], window=window)
        text.append(
            f"| {window if window < 160 else 'Full episode'} | {mean(r, 'success'):.2%} | {mean(select(r, game=30), 'success'):.2%} | {mean(select(r, game=32), 'success'):.2%} |"
        )
    records = [read(p) for p in (folder / "main").rglob("record.json")]
    train_s = sum(m["train_s"] for m in records)
    steps = sum(m["budget"] * len(m["seeds"]) * d.ACTIONS for m in records)
    text += [
        "",
        "## What ran",
        "",
        (
            f"- {feasibility['unique']:,} distinct starting scenes under a key that ignores tile color and includes pose and pocket. Every scene was solved with legal actions by an independent full-information solver. "
            "The training sampler cycles through smaller pools to fill the same number of slots per task. The split holds out complete starts. Individual components such as door positions recur."
        ),
        (
            f"- {len(records)} batches of {d.GROUP} policies, {steps:,} training actions, {train_s:.2f} seconds of synchronized training. "
            "This counts shared preparation just once and all fixed-budget branches and streams. The pilot, warm-up and evaluations are excluded."
        ),
        (
            f"- The network uses {n:,} FP32 parameters ({n * 4:,} bytes). Dropping the value head leaves {(n - 65) * 4:,} bytes. Each live episode needs 256 bytes of recurrent state in addition to its observation and previous action and reward. "
            "Training requires extra storage for optimizer state, rollouts and maps. Individual snapshots and logs are separate research artifacts."
        ),
        "- One PPO update collects 128 × 64 actions, then makes eight optimizer steps across four epochs. All six actions, symbols, colors, object rules, room geometries and the objective mapping stay in one family. The experiment measures recombination within that family.",
        "",
        "[Reproduction and file formats](REPRODUCE.md) · [Per-game trials](trials.csv) · [Learning curves](curve.csv) · [Paired comparisons](differences.csv) · [Stream results](stream.csv) · [Retests](retention.csv) · [Context results](context.csv)",
    ]
    return "\n".join(text) + "\n"


def main(folder, out):
    from figures import charts

    out.mkdir(parents=True, exist_ok=True)
    data = extract(folder)
    data["stream"] = list(stream_table(data))
    data["differences"] = list(paired(data["trials"]))
    data["summary"] = list(summary(data))
    data["context"] = diagnostic(folder, data["trials"])
    for what, rows in data.items():
        csv_out(out / (what + ".csv"), rows)
    (out / "REPORT.md").write_text(markdown(folder, data))
    charts(out, data, LABELS)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT / "results")
    cli.add_argument("--out", type=Path, default=ROOT)
    a = cli.parse_args()
    main(a.root, a.out)
