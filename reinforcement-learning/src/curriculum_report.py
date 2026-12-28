"""Summarize the independent confirmation cohort. Uses only NumPy and Matplotlib."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from analyze import crossing

NAMES = (
    "All required",
    "Any match",
    "No overlap",
    "Exactly one",
    "Numeric order",
    "Reachability",
)
SINGLE = (1, 2, 4, 8, 16, 32)
MIX = 63
BASELINES = {
    0: "Existing agent",
    63: "All six",
    64: "Symbol practice",
    65: "Direct pair practice",
}
FRIENDLY = {
    "scratch": "Fresh",
    "prior": "Existing agent",
    "mixed_reader": "Frozen mixed reader",
    "bank_equal": "Six specialists, equal budget",
    "bank_long": "Six specialists, 6× budget",
    "oracle": "True passage bit",
    "pair_reader": "Frozen pair reader",
    "mixed_maze": "Mixed + maze rehearsal",
    "blocks": "Six blocks",
    "blocks_old_rules": "Blocks + quiz replay",
    "blocks_both": "Blocks + both replays",
    "mixed": "Interleaved",
}


def name(i):
    return BASELINES.get(i, " + ".join(n for n, b in zip(NAMES, SINGLE) if i & b))


def read(root, path):
    with np.load(root / path) as f:
        return dict(f)


def report(root):
    def config(part):
        return json.loads((root / part / "run.json").read_text())

    cfg, nav, rep, comp = map(config, ("", "navigation", "rehearsal", "composition"))
    n = cfg["seeds"] // 2
    selected = slice(n, None)
    draws = np.random.default_rng(2127).integers(n, size=(10000, n))

    def display(x, units=100):
        y = np.asarray(x, dtype=float) * units
        assert y.shape == (n,)
        a, b = np.quantile(y[draws].mean(1), [0.025, 0.975])
        if units == 1:
            return f"{y.mean():,.0f} [{a:,.0f}, {b:,.0f}]"
        return f"{y.mean():.2f} [{a:.2f}, {b:.2f}]"

    def friendly(x):
        if x in FRIENDLY:
            return FRIENDLY[x]
        return name(cfg["names"].index(x))

    data = read(root, "scores.npz")
    q = data["pair"][:, selected]
    z = q[:, :, 0]
    summed = data["composed"][:, selected]
    held = data["retention"][:, selected]
    mix = cfg["names"][MIX]
    cost = cfg["batch"] * cfg["updates"]
    out = [
        "# Reusing logic across tasks",
        "",
        (
            f"{cfg['seeds']} trained agents began with their own saved weights from the earlier quiz and two mazes. "
            f"Agents 0–{n - 1} selected curricula. All results below use agents {n}–{2 * n - 1} on a separate set of input patterns. "
            f"Each practice condition received {cost:,} new decisions unless stated otherwise. "
            "Intervals are 95% percentile intervals from 10,000 bootstrap draws of whole agents, paired across conditions. "
            "They describe variability across agents and sampled questions conditional on this input split. The comparisons are exploratory."
        ),
        "",
        "![Curriculum, composition, retention and transfer](comparison.png)",
        "",
        "## Which lessons transfer?",
        "",
        (
            "Each new menu has four options with two different predicates per option. Only one satisfies both. "
            "Chance is 25%. The direct network sees both statements together. The split test uses the same weights twice and adds the two scores by hand. "
            "The direct pair control practices that target format on separate inputs. Other logic curricula have seen only one statement per option."
        ),
        "",
        "| Practice | Direct, % [95% interval] | Split | Direct after 12,288 more decisions | Old maze retained |",
        "|---|---:|---:|---:|---:|",
    ]
    for i in [0, 64, *SINGLE, MIX, 65]:
        out.append(
            f"| {name(i)} | {display(z[i])} | {summed[i].mean():.1%} | {q[i, :, -1].mean():.1%} | {held[i].mean():.1%} |"
        )
    out += [
        "",
        (
            f"All six minus the selected single rule gives **{display(z[MIX] - z[cfg['best_single']])} percentage points**. "
            f"All required minus numeric order gives {display(z[1] - z[16])} points. Their ranking is uncertain."
        ),
        "",
        "| Rule count | All subsets, mean | Discovery selection | Confirmation, direct |",
        "|---:|---:|---|---:|",
    ]
    for k, mask in enumerate(cfg["best_by_size"], 1):
        group = [i for i in range(1, 64) if i.bit_count() == k]
        out.append(
            f"| {k} | {z[group].mean():.1%} | {name(mask)} | {z[mask].mean():.1%} |"
        )
    out += [
        "",
        (
            "A broader mix covers more of the six tested rules. To estimate the contribution of one family, add it to each of the 31 nonempty subsets that omit it and average within agent. "
            "That redistributes the same practice budget. Removing a rule from the full mix measures its contribution only in that particular context."
        ),
        "",
        "| Family | Mean contribution, points | Full mix minus mix without it, points |",
        "|---|---:|---:|",
    ]
    for bit in SINGLE:
        base = np.array([i for i in range(1, 64) if not i & bit])
        gain = (z[base + bit] - z[base]).mean(0)
        out.append(
            f"| {name(bit)} | {display(gain)} | {display(z[MIX] - z[MIX - bit])} |"
        )
    with (root / "subsets.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["mask", "practice", "cohort", "seed", "direct", "split", "old_maze"]
            + [f"adapt_{p}" for p in cfg["probes"][1:]]
            + list(NAMES)
        )
        for mask in range(len(cfg["names"])):
            for s in range(2 * n):
                w.writerow(
                    [
                        mask,
                        name(mask),
                        "discovery" if s < n else "confirmation",
                        s,
                        data["pair"][mask, s, 0],
                        data["composed"][mask, s],
                        data["retention"][mask, s],
                        *data["pair"][mask, s, 1:],
                        *data["single"][mask, s],
                    ]
                )
    c = read(root, "composition/scores.npz")
    mem = read(root, "composition/memory.npz")

    def series(method):
        return c["curve"][comp["methods"].index(method), selected].mean(1)

    direct = series("direct/" + mix)
    head = series("head/" + mix)
    table = mem["curve"][0, selected].mean(1)
    out += [
        "",
        "## Learning the combination from reward",
        "",
        (
            "The agent now has to learn four different relationships in sequence. Each task has its own input cue. "
            "Training sees nine unordered predicate pairs, evaluation sees the other six and new raw inputs. "
            "Scores average four tasks, each evaluated as it was being learned. The fresh controller is initialized once per agent and continues across all four. "
            "The direct model sees raw clauses. The two smaller models get two thresholded predictions and the cue. There is no hand-coded combination rule in this experiment."
        ),
        "",
        "| Method | " + " | ".join(f"{x:,}" for x in comp["probes"]) + " |",
        "|---|" + "---:|" * len(comp["probes"]),
    ]
    curves = [
        ("Full network, existing agent", series("direct/prior")),
        ("Full network, all six", direct),
        ("Controller, existing agent", series("head/prior")),
    ]
    for i in SINGLE:
        curves.append(("Controller, " + name(i), series("head/" + cfg["names"][i])))
    curves.extend(
        [
            ("Controller, all six", head),
            ("Controller, rehearsed maze", series("head/mixed_maze")),
            ("Controller, equal specialists", series("head/bank_equal")),
            ("Controller, 6× specialists", series("head/bank_long")),
            ("Table, all six", table),
        ]
    )
    for title, vals in curves:
        out.append(
            f"| {title} | " + " | ".join(f"{v:.1%}" for v in vals.mean(0)) + " |"
        )
    which = comp["methods"].index("head/" + mix)
    out += [
        "",
        (
            f"At 1,024 decisions per task the small controller gains **{display(head[:, 3] - direct[:, 3])} points** over full-network adaptation. "
            f"The 64-byte table scores {display(table[:, 1])}% after 64 decisions per task. Those decisions come after rule practice. "
            "The cue and two binary predictions give the table only 16 entries. The table and controller both rely on the manual separation of the statement slots."
        ),
        "",
        "| Relationship | Direct at 1,024 | Controller at 1,024 | Table at 64 |",
        "|---|---:|---:|---:|",
    ]
    for i, task in enumerate(comp["names"]):
        pick = c["order"][selected] == i

        def by_task(values, pick=pick):
            return values[selected][pick].mean()

        out.append(
            f"| {task} | {by_task(c['curve'][comp['methods'].index('direct/' + mix), :, :, 3]):.1%} | "
            f"{by_task(c['curve'][which, :, :, 3]):.1%} | {by_task(mem['curve'][0, :, :, 1]):.1%} |"
        )
    out += [
        "",
        (
            f"On the first combination task the small controller averaged {c['curve'][which, selected, 0, -1].mean():.1%} immediately after training and "
            f"{c['last'][which, selected, 0].mean():.1%} after all four lessons. Reloading each saved controller restored its score. "
            "The table addresses each task separately and retained its scores exactly."
        ),
    ]
    r = read(root, "rehearsal/stats.npz")
    plain = read(root, "rehearsal/plain.npz")
    old = r["maze"][:, selected]
    quizzes = r["single"][:, selected, -1].mean(2)
    out += [
        "",
        "## Retaining earlier lessons",
        "",
        (
            "Each condition sees the same number of new decisions. Blocks teach one rule at a time in random order. Interleaving mixes rules within batches. "
            "Quiz replay adds 16 previously chosen options with their observed rewards per update after the first block. "
            "Maze rehearsal adds a margin loss on four archived actions per update using the old observations. Both cost additional computation."
        ),
        "",
        "| Schedule | Six quizzes at end | Maze B at end | New plain maze, moves |",
        "|---|---:|---:|---:|",
    ]
    for i, method in enumerate(rep["methods"]):
        out.append(
            f"| {friendly(method)} | {quizzes[i].mean():.2%} | {old[i, :, -1].mean():.2%} | {plain['interactions'][i + 1, selected].mean():,.0f} |"
        )
    out += [
        "",
        (
            f"Replaying older quizzes adds {display(quizzes[1] - quizzes[0])} points after blocked lessons. "
            f"Rehearsing maze B during interleaved practice adds {display(old[3, :, -1] - old[4, :, -1])} points on B. "
            f"That rehearsed agent used {display(plain['interactions'][4, selected] - plain['interactions'][0, selected], 1)} extra moves on a different maze compared with the existing agent."
        ),
    ]
    navdata = read(root, "navigation/navigation.npz")
    locked = navdata["curves"][:, :, selected]
    time_idx, hit = crossing(locked)
    moves = navdata["steps"][time_idx]
    ordinary = navdata["plain_steps"][crossing(navdata["plain"][:, selected])[0]]
    recoded = navdata["recoded"][:, :, selected].mean(0)
    methods = nav["methods"]
    j = methods.index("mixed_reader")
    p = methods.index("prior")
    gain = moves[:, p].sum(0) - moves[:, j].sum(0)
    out += [
        "",
        "## DQN navigation",
        "",
        (
            "Plain navigation and the locked sequence are independent branches from the same checkpoints. Locked rooms require fetching a key, crossing a bridge and reaching the goal. "
            "Each direction has two statements whose conjunction signals passability. Direct models receive raw statements. "
            "Frozen readers predict the passage bit and supply it to a copy of the existing navigator. The benchmark specifies how to combine the bits for this task. "
            "Redrawing uses disjoint statements for exactly the same physical moves. The 6× bank spends six times as many practice decisions as the other trained readers."
        ),
        "",
        (
            f"Moves count through the third consecutive check solving at least 90% of starts. Tests occur every 320 moves. "
            f"We cap misses at {navdata['plain_steps'][-1]:,} moves on plain mazes and {navdata['steps'][-1]:,} on locked rooms. "
            "All locked stages use the full training budget before carrying weights forward. The last two columns average over all stages."
        ),
        "",
        "| Approach | Ordinary moves | Locked 1 moves | Misses on 1 | Last locked moves | Original statements | Redrawn |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for i, method in enumerate(methods):
        o = f"{ordinary[i].mean():,.0f}" if i < len(ordinary) else "—"
        out.append(
            f"| {friendly(method)} | {o} | {moves[0, i].mean():,.0f} | {n - hit[0, i].sum()} | {moves[-1, i].mean():,.0f} | "
            f"{locked[:, i, :, -1].mean():.2%} | {recoded[i].mean():.2%} |"
        )
    out += [
        "",
        (
            f"With the frozen mixed reader the first locked maze takes {display(moves[0, p] - moves[0, j], 1)} fewer moves to criterion than the existing agent with raw statements. "
            f"Summing capped times across four layouts saves {display(gain, 1)} moves against {cost:,} practice decisions. "
            "These sums describe learning speed. Actual training continued to the cap. A quiz choice and a maze move can also have different costs."
        ),
        "",
        "The new passage classification accuracies cover every cell, possession flag and direction, including unreachable states.",
        "",
        "| Reader | Passage accuracy on redrawn statements | Starts solved |",
        "|---|---:|---:|",
    ]
    for i, reader in enumerate(nav["readers"]):
        out.append(
            f"| {friendly(reader)} | {navdata['reader_recoded'][:, i, selected].mean():.2%} | {recoded[methods.index(reader)].mean():.2%} |"
        )
    out += [
        "",
        f"After the final stage the frozen mixed reader's navigator solved {navdata['on_first'][-1, j, selected].mean():.2%} of first-layout starts. Its saved first-stage policy solved {locked[0, j, :, -1].mean():.2%}. The exact action tables need 32 bytes per layout, plus the map identity and state encoding.",
        "",
        "See the [experiment guide](DESIGN.md) for the inputs, controls and commands. The [CSV](subsets.csv) includes separate scores for every seed and curriculum.",
    ]
    (root / "REPORT.md").write_text("\n".join(out) + "\n")
    from curriculum_plot import compare

    compare(root, z, head, direct, table, old, recoded, methods, mix, comp["probes"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
