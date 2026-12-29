"""Rebuild public tables, graphics and the offline explorer. No training or GPU needed."""

import argparse
import csv
from pathlib import Path

import numpy as np
import settings as s
from analysis_tables import (
    LABELS,
    ROOT,
    differences,
    mean,
    read,
    take,
    training,
    writing,
)

NAMES = {
    "last": "Last four arrivals",
    "initial": "Attention before training",
    "trained": "Attention after training",
    "deduplicate": "Attention, skip repeats",
    "shuffled": "Shuffled rewards",
    "reward": "Learned from reward",
    "rare": "Keep rare symbols",
    "marked": "Keep marked notes",
}


def csv_file(out, rows):
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow(
                {k: round(v, 9) if isinstance(v, float) else v for k, v in row.items()}
            )


def markdown(root, sc, wr, diff):
    out = [
        "# Four notes and a hundred moves",
        "",
        "We compared four policies over 16 paired seeds. Each agent received rewards for choosing the correct road action and the correct delivery code. Neither the customer nor the code was predictable from the road. The main outcome was delivery success on a balanced set of 4,096 cases per seed after training directly at 100 moves. Chance is 25%.",
        "",
        "![Delivery accuracy and four-slot memory writing](comparison.svg)",
        "",
        "## Direct training at 100 moves",
        "",
        "| Model | Road signs | Delivery | All four edits correct | All codes distinct | At confirmation or cap | Passes |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for a in s.ARMS:
        r = take(sc, stage="direct", arm=a)
        out.append(
            f"| {LABELS[a]} | {mean(r, 'road'):.2%} | {mean(r, 'gap100'):.3%} | {mean(r, 'all_four'):.2%} | {mean(r, 'distinct'):.2%} | {mean(r, 'selected'):.2%} | {sum(x['passed'] for x in r)}/16 |"
        )
    out += [
        "",
        "The first four accuracy columns use final weights. The confirmation column uses the validation-selected checkpoint on the same separate test bank. Each set of four edits holds the other notes, question, order, road and action noise fixed while the requested code takes all possible values. The distinct subset includes 384 tests per seed where all four codes differ. Road scores use 256 fresh journeys per seed.",
        "",
        "### Paired uncertainty",
        "",
        "| Difference in final delivery success | Percentage points | 95% interval | First higher |",
        "|---|---:|---:|---:|",
    ]
    for r in take(diff, field="gap100")[:3]:
        out.append(
            f"| {LABELS[r['first']]} minus {LABELS[r['second']]} | {100 * r['delta']:+.2f} | {100 * r['lo']:+.2f} to {100 * r['hi']:+.2f} | {r['positive']}/16 |"
        )
    out += [
        "",
        "A paired percentile bootstrap resamples the 16 complete seed histories 20,000 times. Intervals condition on this task and these tests. A seed pairing matches games and random draws. The two Transformer models also share initialization. [All contrasts](differences.csv).",
        "",
        "### Cost of direct training",
        "",
        "| Model | Updates charged | Decisions charged | Training time charged | Full 256 updates | Mean during learning |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for a in s.ARMS:
        r = take(sc, stage="direct", arm=a)
        out.append(
            f"| {LABELS[a]} | {mean(r, 'charged'):.2f} | {mean(r, 'actions'):,.0f} | {mean(r, 'seconds'):.4f} s | {mean(r, 'final_seconds'):.3f} s | {mean(r, 'curve'):.2%} |"
        )
    out += [
        "",
        "Passing requires at least 90% delivery success at two consecutive validation checks on 1,024 games, starting at zero and spaced four updates apart. We charge through the second check. A miss costs the full 256 updates. The learning average is trapezoidal area over the entire validation curve divided by 256. A capped cost cannot tell us when an unsuccessful student would pass.",
        "",
        "An update is 128 episodes with four observation-only notes, 100 road actions and one delivery per episode. All direct runs continued for 3,309,568 decisions. Training time is synchronized wall time on one RTX 5090 with four policies in parallel, excluding compilation, warm-up, testing and disk access. Each seed is charged through its own stopping block using the shared clock. These are throughput measurements. They do not estimate single-request latency.",
        "",
        "## Can we start small?",
        "",
        "The same four models trained from scratch at eight moves, then answered longer games before any further practice. The last column shows what happened after another 256 updates on 100 moves. The repeated policy starts from the eight-move endpoint and a fresh optimizer.",
        "",
        "| Eight-move education | 8 moves | 50 | 100 | 200 | 100 after practice |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for a in s.ARMS:
        r = take(sc, arm=a, stage="short")
        transfer = take(sc, arm=a, stage="transfer")
        out.append(
            f"| {LABELS[a]} | {mean(r, 'gap8'):.3%} | {mean(r, 'gap50'):.3%} | {mean(r, 'gap100'):.3%} | {mean(r, 'gap200'):.3%} | {mean(transfer, 'gap100'):.3%} |"
        )
    out += [
        "",
        "### Pay for the short games too",
        "",
        "| Model | Short training | New updates charged | Total decisions to confirmation or cap | Total time | Passes after transfer |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for a in s.ARMS:
        r = take(sc, arm=a, stage="transfer")
        out.append(
            f"| {LABELS[a]} | {mean(r, 'pre_seconds'):.4f} s | {mean(r, 'charged'):.2f} | {mean(r, 'pre_actions') + mean(r, 'actions'):,.0f} | {mean(r, 'pre_seconds') + mean(r, 'seconds'):.4f} s | {sum(x['passed'] for x in r)}/16 |"
        )
    out += [
        "",
        "The short stage costs 294,912 decisions across 32,768 trials. Each backpropagation covers the entire episode. At fixed updates, each model sees equally many questions regardless of road length. A shorter road reduces work per question. The eight-move and 100-move action sampling rules, actions and input alphabet are identical. There is no new game mechanic to discover.",
        "",
        "## Which observation changed the decision?",
        "",
        "The next two tests use direct-training endpoints. First change one code by one step modulo four while keeping all other observations and the action noise fixed. Then restart with four bytes from disk plus the final question. The recent-only control restores the last four road signs, with the same storage budget.",
        "",
        "| Model | Changed answer on relevant edit | Changed answer on irrelevant edit | Restore four notes | Restore last four signs |",
        "|---|---:|---:|---:|---:|",
    ]
    for a in s.ARMS:
        r = take(sc, arm=a, stage="direct")
        out.append(
            f"| {LABELS[a]} | {mean(r, 'target_change'):.3%} | {mean(r, 'decoy_change'):.3%} | {mean(r, 'restore'):.3%} | {mean(r, 'fifo'):.3%} |"
        )
    out += [
        "",
        "A change alone need not be correct. The all-four test above checks whether the answer followed each possible code. Removing the notes always leaves exactly 25% because the four otherwise identical tests have all four possible correct answers. Under the four-note mask, road tokens never reach the delivery decision. Its invariance to longer delays is built into that mask.",
        "",
        "## Who decides what to store?",
        "",
        "Two exploratory comparisons used the same frozen full-history Transformer as reader. We shuffled the four notes among 100 road signs and hid the query during storage. Each writer kept four observation bytes. A new process loaded those bytes and the question. No other observations were available to the reader.",
        "",
        "| Writer | Mean notes kept | Distinct bytes | Requested note kept | All four notes kept | Delivery |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for writer, name in NAMES.items():
        r = take(wr, writer=writer)
        out.append(
            f"| {name} | {mean(r, 'count'):.3f} | {mean(r, 'unique'):.3f} | {mean(r, 'requested'):.2%} | {mean(r, 'complete'):.2%} | {mean(r, 'success'):.2%} |"
        )
    cost = read(root / "writer" / "cost.json")
    out += [
        "",
        "[The first rule](WRITE-TEST.md) ranks token types by their maximum attention across heads and possible questions. It has no access to the actual question. Repeated signs can fill the buffer. We then tried [four additional rules](WRITER.md), including suppressing duplicates and training a separate writer with a policy gradient. The frequency rule is a particularly important control because each customer appears only once and the same four road symbols recur.",
        "",
        f"The reward writer fit 20 logits in 128 updates of 256 fresh trips. This used 32,768 extra simulated trips per writer with no new reader training. The reward and shuffled-reward writers ran together. They took {np.mean(cost['train_s']):.4f} seconds on average for four pairs in parallel after warm-up. A byte rank per token is enough at deployment. A comparison with each control appears in [differences.csv](differences.csv).",
        "",
        "## Size and scope",
        "",
        "| Policy | FP32 weights including value prediction | Working memory for one ongoing trip |",
        "|---|---:|---|",
        "| Both GRUs | 26,117 parameters · 104,468 B | 256 B hidden state |",
        "| Full Transformer | 26,309 parameters · 105,236 B | 104 raw bytes or 53,248 B as cached keys and values |",
        "| Four-note Transformer | 26,309 parameters · 105,236 B | 4 raw bytes or 2,048 B as cached keys and values |",
        "",
        "Memory figures are payloads before the final question. Each symbol fits in one byte here. One layer uses two 64-element vectors per token in a conventional FP32 cache. We persisted raw bytes and recomputed projections. The cache counts are calculated alternatives. A separate compiled priority table costs 20 B per reader, shared across trips. File headers, optimizer tensors and temporary activations are excluded.",
        "",
        f"The main PPO runs used {sum(r['final_actions'] for r in sc):,} decisions in {sum(r['final_seconds'] for r in sc) / s.GROUP:.2f} seconds of measured training. Four separate pilot seeds were excluded. The road is independent of what the agent does. This measures remembering and using a random association while making other decisions. It leaves open long-horizon navigation, unfamiliar vocabularies and the management of a growing library of skills.",
        "",
        "[Training plan](PLAN.md) · [Reproduction](REPRODUCE.md) · [Seed results](trials.csv) · [Learning curves](curve.csv) · [Storage outcomes](writers.csv)",
    ]
    return "\n".join(out) + "\n"


def main(root, out):
    from viewer import export

    out.mkdir(exist_ok=True, parents=True)
    scores, curves = training(root)
    writers = list(writing(root))
    diff = list(differences(scores, writers))
    for name, rows in (
        ("trials", scores),
        ("curve", curves),
        ("writers", writers),
        ("differences", diff),
    ):
        csv_file(out / f"{name}.csv", rows)
    (out / "REPORT.md").write_text(markdown(root, scores, writers, diff))
    export(root, out, scores, writers, NAMES)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT / "results")
    cli.add_argument("--out", type=Path, default=ROOT)
    a = cli.parse_args()
    main(a.root, a.out)
