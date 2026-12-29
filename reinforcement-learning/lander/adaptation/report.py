"""Rebuild the measured report, paired differences and optional local viewer."""

import argparse
import csv
from pathlib import Path

import measure as m
import viewer
from measure import LABELS, NAMES, OLD, TASKS, VISITS, mean, one, take


def writecsv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow(
                {k: f"{v:.9f}" if isinstance(v, float) else v for k, v in row.items()}
            )


def pct(rows, k):
    return f"{mean(rows, k):.1%}"


def table(rows):
    return ["| " + " | ".join(map(str, row)) + " |" for row in rows]


def count(rows, name):
    return f"{sum(r[name] for r in rows)}/{len(rows)}"


def write_report(data, root):
    trials = data["trials"]
    target = take(trials, task="weak")
    scratch = take(target, arm="scratch")
    base_time = mean(scratch, "new_s")
    base_updates = mean(scratch, "updates")
    controls = data["inflight"]
    meta = m.read(root / "env.json")
    text = [
        "# Can a pilot cope on its first flight?",
        "",
        "Six matched training seeds on discrete LunarLander-v3. Each pilot gets 32 new game starts per world. The first-flight column asks how often the pilot lands with no weight updates in that world. Every episode starts from a reset with no information carried from other test flights.",
        "",
        "[How it works](README.md) · [Protocol](PLAN.md) · [Memory](MEMORY.md) · [In-flight tests](PROBES.md) · [Reproduce](REPRODUCE.md)",
        "",
        "![Landing rates and training clocks](comparison.svg)",
        "",
        "## Switching to weaker thrust",
        "",
        "The main engine loses 18% of its impulse. Gravity returns to normal and the wind stops. Home pilots took steering and throttle lessons followed by the original game. Sequence pilots then practiced high gravity, wind, and both, in that order. Mixed pilots got the same number of actions interleaved. Effect means PPO with the fitted engine-effect adjustment. The arrows exchange learning methods at the switch.",
        "",
        "| Method | First flight | After 8 | Passed at 0 | Ever passed | Test at first pass or cap | Mean return then |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for a, name in NAMES.items():
        q = take(target, arm=a)
        text += table(
            [
                [
                    name,
                    pct(q, "zero"),
                    pct(q, "eight"),
                    count(q, "immediate"),
                    count(q, "passed"),
                    pct(q, "selected_land"),
                    f"{mean(q, 'selected_reward'):.1f}",
                ]
            ]
        )
    text += [
        "",
        "After 8 means 32,768 new game actions for everyone. Competence requires at least 16 successful landings on 20 separate validation starts. Checks occur at 0, 4, 8, 12, 16 and every 8 updates through 96 if needed. The endpoint is the first pass or the cap for a miss. Testing continues through update 8 even after an earlier pass so we can compare equal practice budgets. Test scores never determine the checkpoint.",
        "",
        "### How much training did it take?",
        "",
        f"Warm learning time on one {meta['device']}, including the serial Box2D driver, action sampling, optimization and any sleep. New time starts at the switch. Total time adds earlier lessons and full-game practice. Speed ratios divide the mean capped scratch PPO time by each method’s mean. When pass counts differ, the ratios describe spending through the check or limit and cannot establish equal-quality speedups.",
        "",
        "| Method | New PPO updates | Fewer vs scratch | New actions | New s | New speed | Prior s | Total s | Total speed | Total actions |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a, name in NAMES.items():
        q = take(target, arm=a)
        u = mean(q, "updates")
        seconds = mean(q, "new_s")
        total = mean(q, "total_s")
        text += table(
            [
                [
                    name,
                    f"{u:.2f}",
                    f"{base_updates - u:.2f}",
                    f"{mean(q, 'actions'):,.0f}",
                    f"{seconds:.3f}",
                    f"{base_time / seconds:.2f}×" if seconds else "Immediate",
                    f"{mean(q, 'prior_s'):.3f}",
                    f"{total:.3f}",
                    f"{base_time / total:.2f}×",
                    f"{mean(q, 'total_actions'):,.0f}",
                ]
            ]
        )
    text += [
        "",
        "### Pairs where scratch PPO passed",
        "",
        "Conditioning on passing can bias the comparison. This check shows how much the headline time savings depend on the runs that stopped at the cap.",
        "",
        "| Method | Pairs passing both | New PPO updates | Scratch updates | Total s | Scratch s | Test at pass | Scratch test |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("direct", "plain_to_effect", "series", "sleep", "mixed"):
        paired = [
            (r, one(scratch, seed=r["seed"]))
            for r in take(target, arm=arm)
            if r["passed"] and one(scratch, seed=r["seed"])["passed"]
        ]
        if not paired:
            continue
        x, y = zip(*paired, strict=True)
        text += table(
            [
                [
                    NAMES[arm],
                    len(x),
                    f"{mean(x, 'updates'):.2f}",
                    f"{mean(y, 'updates'):.2f}",
                    f"{mean(x, 'total_s'):.3f}",
                    f"{mean(y, 'total_s'):.3f}",
                    pct(x, "selected_land"),
                    pct(y, "selected_land"),
                ]
            ]
        )
    text += [
        "",
        "Each new PPO update uses 4,096 steps. The original 48 control updates took 2,048 steps each. A sequence adds 24 real-game updates to the home pilot. Old wall times are charged from [the original GPU trials](../causal/trials.csv). Those used an earlier execution path. The new study captures PPO optimization in CUDA graphs. Validation, testing, I/O, graph construction and a one-time 261.64 s curriculum design call are excluded. See [per-seed clocks and actions](trials.csv) for separate counters. All policies have 4,996 FP32 weights, or 19,984 bytes.",
        "",
        "### Was the advantage consistent?",
        "",
        "Each difference is the first method minus the second. Landing differences are percentage points. Intervals are paired 95% bootstrap intervals over six training seeds, using 20,000 resamples. Flight starts are shared. Small samples and multiple comparisons make these estimates exploratory.",
        "",
        "| Comparison | First-flight gap [95%] | After 8 gap [95%] | New updates [95%] |",
        "|---|---:|---:|---:|",
    ]

    def diff(t, a, b, k, scale=100):
        r = one(data["differences"], task=t, arm=a, reference=b, metric=k)
        return f"{r['difference'] * scale:+.1f} [{r['lo'] * scale:+.1f}, {r['hi'] * scale:+.1f}]"

    for a, b in [
        ("direct", "scratch"),
        ("direct_effect", "direct"),
        ("plain_to_effect", "direct"),
        ("series", "direct"),
        ("series_effect", "series"),
        ("sleep", "series"),
        ("sleep_effect", "series_effect"),
        ("mixed", "series"),
    ]:
        text += table(
            [
                [
                    NAMES[a] + " vs " + NAMES[b],
                    diff("weak", a, b, "zero"),
                    diff("weak", a, b, "eight"),
                    diff("weak", a, b, "updates", 1),
                ]
            ]
        )
    text += [
        "",
        "## What happened on the three practice worlds?",
        "",
        "Each cell shows first flight → after eight PPO updates. Scratch pilots restart in each column. Home pilots restart from their original normal-flight weights. The other four rows carry forward the weights from the preceding column. The first stage is shared by the matching home and sequence controls. No arm gets extra online practice to reach a target in these three worlds.",
        "",
        "| Method | Gravity 11.75 | Wind 15, turbulence 1.5 | Gravity and wind |",
        "|---|---:|---:|---:|",
    ]
    for a in m.SHORT:
        row = [NAMES[a]]
        for task in VISITS:
            q = take(trials, task=task, arm=a)
            row.append(pct(q, "zero") + " → " + pct(q, "eight"))
        text += table([row])
    text += [
        "",
        "## Did the kind of practice matter?",
        "",
        "An [exploratory control](ORDER.md) after seeing the first transfer results. Each method uses the same ordinary home pilot. All except the first get exactly 24 more PPO updates, or 98,304 actions. Each faces another 32 fresh starts, with either 82% main thrust or 75% steering thrust. The latter condition was never practiced. No learning during these tests.",
        "",
        "| Practice | Additional s | Total s | Weak main | Weak side jets |",
        "|---|---:|---:|---:|---:|",
    ]
    for a, name in [
        ("home", "None"),
        ("repeat", "More ordinary flight"),
        ("series", "Gravity → wind → both"),
        ("reverse", "Both → wind → gravity"),
        ("sleep", "Gravity → wind → both + sleep"),
        ("mixed", "All three interleaved"),
    ]:
        q = take(data["order"], arm=a)
        text += table(
            [
                [
                    name,
                    f"{mean(q, 'practice_s'):.3f}",
                    f"{mean(q, 'total_s'):.3f}",
                    pct(take(q, task="weak"), "land"),
                    pct(take(q, task="side"), "land"),
                ]
            ]
        )
    text += [
        "",
        f"Original sequence minus more home practice gave {diff('order_weak', 'series', 'repeat', 'land')} percentage points for weak main thrust and {diff('order_side', 'series', 'repeat', 'land')} for weak steering. These are new episode starts with the same six training seeds. [Per-pilot controls](order.csv).",
    ]
    text += [
        "",
        "## What survived practice and sleep?",
        "",
        "After the three environments we tested all four familiar worlds, then repeated the tests after eight weak-engine updates. Each world has equal weight. The library keeps each stage's policy and is told which one to use. All other rows use a single policy with no world label.",
        "",
        "| Method | Before weak practice | After 8 | Home after 8 | Gravity after 8 | Wind after 8 | Both after 8 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for a in OLD:
        q = take(data["retention"], arm=a)
        before = take(q, moment="before")
        after = take(q, moment="after")
        text += table(
            [
                [
                    NAMES[a],
                    pct(before, "land"),
                    pct(after, "land"),
                    *[pct(take(after, task=t), "land") for t in TASKS[:-1]],
                ]
            ]
        )
    known = take(data["retention"], arm="series", moment="before")
    text += table(
        [
            [
                "Four policies, given the world",
                pct(known, "at_visit"),
                pct(known, "at_visit"),
                *[pct(take(known, task=t), "at_visit") for t in TASKS[:-1]],
            ]
        ]
    )
    text += [
        "",
        "Sleep distills 256 stored decisions per world into the active policy, 64 imitation updates after practice update 4 and another 64 after update 8. This table isolates the immediate change on the same 32 flights during the second sleep. The full sequence comparison above includes earlier sleeps too.",
        "",
        "| Task | PPO before → after sleep | Effect PPO before → after sleep | Mean s for both sleeps per pilot |",
        "|---|---:|---:|---:|",
    ]
    for task in TASKS[1:]:
        q = take(data["sleep"], task=task)
        row = [LABELS[task]]
        for a in ("sleep", "sleep_effect"):
            r = take(q, arm=a)
            row.append(pct(r, "before") + " → " + pct(r, "after"))
        text += table([[*row, f"{mean(q, 'seconds'):.3f}"]])
    text += [
        "",
        "Notes cost 6,144 bytes per world for continued rehearsal. The active pilot can fly without the notes. Four stored policies occupy 79,936 weight bytes. A four-world index uses another 768 bytes. The size figures exclude headers, optimizer state and temporary inference memory.",
        "",
        "## Can it work out what changed in a single flight?",
        "",
        "Braking uses the home pilot, estimates free fall and braking from its own actions, and adjusts the apparent descent speed using a stopping-distance rule. The library matches the first coast response to a known world, then uses that stored pilot after four probes. For comparison the same final sequence pilot flies with and without those probes. We gave the agents these inference rules. No agent sees gravity, weather or thrust settings.",
        "",
        "| World | Home | Home + braking | Last pilot | Last + probes | Library + probes | Recognized world |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task in TASKS:
        q = take(controls, task=task)
        text += table(
            [
                [
                    LABELS[task],
                    *[pct(q, k) for k in ("home", "brake", "last", "probe", "route")],
                    pct(q, "recognized") if task != "weak" else "Unseen",
                ]
            ]
        )
    cal = m.read(root / "calibration.json")
    text += [
        "",
        f"Calibration used 16 short starts in each familiar world for 256 actions in {sum(cal['seconds']):.3f} s total. Only the 64 home actions are needed for braking or for button matching. Each diagnostic flight includes its own probes and their consequences. On weak thrust the braking adjustment changed first-flight landings by {diff('weak', 'brake', 'home', 'brake')} percentage points.",
        "",
        "### Hidden controls on two kinds of flight",
        "",
        "The pilot uses coast and each of three buttons once. It compares the speed and spin changes against its stored 36-byte home response table and picks the closest of six possible assignments. The engine positions can change, but coast stays fixed. We provided that constraint. The first three rows use the same 36 starts per pilot in gravity plus wind. Shuffle contains each possible mapping six times, including normal wiring.",
        "",
        "| Wiring | Unchanged | Same probes only | Infer and remap | Correctly identified | Given the wiring, no probes |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for pattern in ("normal", "swap", "shuffle", "combination"):
        q = take(data["wiring"], mode=pattern)
        text += table(
            [
                [
                    pattern.title(),
                    *[
                        pct(q, k)
                        for k in ("frozen", "probe", "infer", "recognized", "oracle")
                    ],
                ]
            ]
        )
    c = take(data["wiring"], mode="combination")
    text += [
        "",
        f"The [combination follow-up](COMBINATION.md) repeats the test on fresh starts with the shuffled buttons **and** weak main thrust in calm, normal gravity. The pilot, reference and decision rule are unchanged. Landings rose from {pct(c, 'probe')} with probes to {pct(c, 'infer')} with remapping. The paired change was {diff('combination', 'infer', 'probe', 'infer')} percentage points. Each layout test uses 36 physical starts shared across the six pilots. The four initial actions are fixed, so their responses repeat across pilots.",
        "",
        f"On shuffled controls the change from using the match, compared with the identical probe sequence alone, was {diff('shuffle', 'infer', 'probe', 'infer')} percentage points. Recognizing the controls and landing in the wind are separate outcomes.",
        "",
        "## Exploratory test of imagined flights",
        "",
        "We reserved another 32 real starts per world for [this follow-up](DREAMS.md) after seeing early difficulties with the combined conditions. Each ordinary home pilot tried a small affine adjustment in a simplified GPU simulator. The fixed and varied simulations have the same search budget. Both keep nominal engine strength. The adjustment folds into the existing weights. The final row also uses the in-flight braking rule.",
        "",
        "| Practice | Home | Gravity | Wind | Both | Weak thrust | Extra s | Simulated actions |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a, name in [
        ("home", "Home pilot"),
        ("fixed", "Fixed"),
        ("varied", "Varied"),
        ("varied_brake", "Varied + braking"),
    ]:
        q = take(data["dreams"], arm=a)
        text += table(
            [
                [
                    name,
                    *[pct(take(q, task=t), "land") for t in TASKS],
                    f"{mean(q, 'seconds'):.3f}",
                    f"{mean(q, 'synthetic_actions'):,.0f}",
                ]
            ]
        )
    text += [
        "",
        f"Varied minus fixed on both changes was {diff('extra_both', 'varied', 'fixed', 'land')} percentage points. On the weak engine it was {diff('extra_weak', 'varied', 'fixed', 'land')}. Extra seconds cover 16 search rounds and folding the result into the policy, excluding setup, diagnostic flights and calibration. The varied weights are reused for the last row. Simulated actions are active steps before termination and use a cheaper physics model.",
        "",
        "[Trial data](trials.csv) · [Validation histories](curves.csv) · [Sleep](sleep.csv) · [Retention](retention.csv) · [In-flight estimates](inflight.csv) · [Wiring](wiring.csv) · [Simulated practice](dreams.csv) · [Paired differences](differences.csv)",
        "",
    ]
    return "\n".join(text)


def main(root, out, interactive):
    out.mkdir(exist_ok=True, parents=True)
    data = m.analyze(root)
    for key, rows in data.items():
        writecsv(out / (key + ".csv"), rows)
    (out / "REPORT.md").write_text(write_report(data, root))
    (out / "comparison.svg").write_text(viewer.graphic(data))
    if interactive:
        viewer.render(root, data, out / "explorer.html")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--root", type=Path, default=m.HERE / "results")
    args.add_argument("--out", type=Path, default=m.HERE)
    args.add_argument("--interactive", action="store_true")
    opts = args.parse_args()
    main(opts.root, opts.out, opts.interactive)
