"""Audit advancement and paired measurements and generate the offline leaderboard."""

import argparse
import csv
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
GATES = [
    "sanity",
    "basic",
    "unfamiliar",
    "practice",
    "retention",
    "reversed",
    "audit",
    "short",
    "switch",
    "rank",
    "sealed",
]


def load(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def avg(rows, k):
    return mean(float(r[k]) for r in rows)


def interval(deltas):
    m = mean(deltas) * 100
    h = 1.97 * stdev(deltas) * 100 / math.sqrt(len(deltas))
    return f"{m:+.2f} [{m - h:+.2f}, {m + h:+.2f}]"


def check(root, out):
    a = load(root / "gates.csv")
    b = load(root / "final.csv")
    ab = load(root / "ablation.csv")
    trials = load(root / "sealed.csv")
    detail = load(root / "audit.csv")
    by_id = defaultdict(list)
    counts = []
    active = set(map(str, range(576)))
    for gate in GATES:
        subset = [r for r in a + b if r["gate"] == gate]
        assert len(subset) == len(active) and {r["id"] for r in subset} == active, gate
        kept = set()
        for r in subset:
            i = r["id"]
            by_id[i].append(r)
            if r["decision"] in {"advance", "pass", "confirmed"}:
                kept.add(i)
            if "pass" in r:
                assert int(r["pass"]) == (i in kept)
            if gate in ("audit", "sealed"):
                group = [
                    x for x in (detail if gate == "audit" else trials) if x["id"] == i
                ]
                assert (
                    len({x["seed"] for x in group})
                    == len(group)
                    == (32 if gate == "audit" else 192)
                )
                for key in ("arrival", "warm", "off", "scratch", "equal", "reverse"):
                    assert abs(avg(group, key) - float(r[key])) < 0.00001
            if gate == "sealed":
                v = {
                    k: float(r[k])
                    for k in ["warm", "scratch", "equal", "reverse", "off"]
                }
                assert (i in kept) == (
                    v["warm"] >= 0.81
                    and v["warm"] >= v["scratch"] + 0.06
                    and v["warm"] >= v["equal"] - 0.015
                    and v["reverse"] >= 0.70
                    and v["off"] <= 0.045
                )
        counts.append((gate, len(active), len(kept)))
        active = kept
    assert {x["id"] for x in ab} == active
    rank = [r for r in b if r["gate"] == "rank"]
    assert all(
        float(a["merit"]) >= float(b["merit"]) for a, b in itertools.pairwise(rank)
    )
    positions = {r["id"]: idx for idx, r in enumerate(rank, 1)}
    board = []
    for i, rows in by_id.items():
        first = rows[0]
        r = rows[-1]
        record = {
            k: first[k]
            for k in ["id", "architecture", "rule", "branch", "alpha", "weight_bytes"]
        }
        record["alpha"] = round(float(first["alpha"]), 2)
        record.update(
            rank=positions.get(i, ""),
            stage=len(rows),
            gate=r["gate"],
            decision=r["decision"],
        )
        for k in ["arrival", "warm", "scratch", "equal", "off", "reverse"]:
            value = round(100 * float(r[k]), 3)
            if k in ("warm", "scratch", "equal") and len(rows) < 4:
                value = ""
            if k == "reverse" and len(rows) in [1, 2, 3, 4, 5, 8]:
                value = ""
            record[k] = value
        record["job_ms"] = round(1000 * sum(float(v["job_s"]) for v in rows), 4)
        board.append(record)
    board.sort(
        key=lambda r: (
            r["decision"] != "confirmed",
            -r["stage"],
            r["rank"] or 999,
            int(r["id"]),
        )
    )
    out.mkdir(exist_ok=True, parents=True)
    with (out / "candidates.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=board[0], lineterminator="\n")
        w.writeheader()
        w.writerows(board)
    text = [
        "# Which designs passed?",
        "",
        "The first seven stages formed the initial screen. After seeing how many passed, we added four harder gates on fresh samples. Rank was frozen before the last gate. No failed entry was tested in a later stage.",
        "",
        "| Gate | Entered | Passed | Eliminated |",
        "|---|---:|---:|---:|",
    ]
    for g, x, y in counts:
        text.append(f"| {g} | {x} | {y} | {x - y} |")
    text += [
        "",
        "## Results on the last exam",
        "",
        "Each score is the percentage of ticks within one unit of the center, averaged over 192 seed pairs. An agent can recover after leaving the road. The score allows repeated departures. Each arm saw the same test disturbances.",
        "",
        "| ID | Earlier rank | Representation | Update | Arrival | +128 | Fresh 128 | Fresh 896 | Off road | Reversed +384 | Gate |",
        "|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    selected = sorted(
        (x for x in board if x["gate"] == "sealed"), key=lambda x: x["rank"]
    )
    for row in selected:
        text.append(
            "| {id} | {rank} | {architecture} | {rule} | {arrival:.2f} | {warm:.2f} | {scratch:.2f} | {equal:.2f} | {off:.2f} | {reverse:.2f} | {decision} |".format(
                **row
            )
        )
    text += [
        "",
        "Each learner got 768 prior transitions, then 128 on the new road. The two scratch columns match either new experience or the total budget. Reversal is a separate copy of the prior, retrained on reversed controls. A candidate can miss the gate if **its own scratch version is strong**. Compare absolute performance as well as the gap.",
        "",
        "| ID | Gain over fresh 128 in points | Gain over fresh 896 in points | Prior µs | New µs | Fresh 128 µs |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in selected:
        i = row["id"]
        subset = [v for v in trials if v["id"] == i]
        row = by_id[i][-1]
        gains = [
            interval([float(v["warm"]) - float(v[k]) for v in subset])
            for k in ["scratch", "equal"]
        ]
        clocks = [
            f"{float(row[k]) * 1e6 / 192:.2f}" for k in ["pre_s", "new_s", "scratch_s"]
        ]
        text.append("| " + " | ".join([i] + gains + clocks) + " |")
    text += [
        "",
        "Intervals use paired seed differences and an approximate 95% normal interval. The roads are fixed examples. Microsecond timings cover training only under four concurrent workers. The separate 896 and reversal timings are part of the job totals. Do not use these clocks to rank close candidates.",
        "",
        "## Switching off simulator branches",
        "",
        "Each row uses 256 new roads. Every learner gets 768 source outcomes. Ordinary training uses one action per visited state. The other two methods evaluate three actions per state, either with identical or independent simulated disturbances. The action that advances the car uses the original noise in both. All evaluations use frozen policies.",
        "",
        "| ID | Ordinary | Shared | Independent | Shared minus ordinary, points | Shared minus independent, points | Off road ordinary → shared | Reversed at arrival, shared |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i in sorted(active):
        modes = [
            [x for x in ab if x["id"] == i and int(x["mode"]) == j] for j in range(4)
        ]
        keys = [[x["seed"] for x in g] for g in modes]
        assert len(set(keys[0])) == 256 and all(k == keys[0] for k in keys)
        diffs = [
            interval(
                [
                    float(p["arrival"]) - float(q["arrival"])
                    for p, q in zip(modes[1], modes[j], strict=True)
                ]
            )
            for j in [0, 2]
        ]
        x, y, z = [100 * avg(g, "arrival") for g in modes[:3]]
        text.append(
            f"| {i} | {x:.2f} | {y:.2f} | {z:.2f} | {diffs[0]} | {diffs[1]} | {100 * avg(modes[0], 'off'):.2f} → {100 * avg(modes[1], 'off'):.2f} | {100 * avg(modes[1], 'reverse'):.2f} |"
        )
    if active:
        feedback = modes[3]
        text += [
            "",
            f"The fixed feedback controller scored **{100 * avg(feedback, 'arrival'):.2f}%** with **{100 * avg(feedback, 'off'):.2f}%** off-road ticks, with zero learning. Reversed controls reduced it to {100 * avg(feedback, 'reverse'):.2f}%. These are invented dynamics, with no claim about driving on a real road.",
        ]
    for feature in ["architecture", "rule", "branch"]:
        text += [
            "",
            "## Counts by " + feature,
            "",
            "| Value | Entered | Passed first audit | Made exam | Confirmed |",
            "|---|---:|---:|---:|---:|",
        ]
        for value in sorted({r[feature] for r in board}):
            q = [r for r in board if r[feature] == value]
            text.append(
                f"| {value} | {len(q)} | {sum(r['stage'] > 7 for r in q)} | {sum(r['stage'] == 11 for r in q)} | {sum(r['decision'] == 'confirmed' for r in q)} |"
            )
    (out / "REPORT.md").write_text("\n".join(text) + "\n")
    page = (HERE / "template.html").read_text()
    (out / "tournament.html").write_text(
        page.replace("__BOARD__", json.dumps(board, separators=(",", ":"))).replace(
            "__COUNTS__", json.dumps(counts)
        )
    )
    print("Verified", len(by_id), "candidates and", len(trials), "last-exam runs.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=HERE / "results")
    p.add_argument("--out", type=Path, default=HERE)
    args = p.parse_args()
    check(args.root, args.out)
