"""A static summary and a self-contained viewer of real, matched choices."""

import json
from pathlib import Path

import numpy as np
import settings as s
from analysis_tables import EXTRA, WRITERS, mean, quartets, take


def graphic(scores, writers):
    ink = "#142e3c"
    muted = "#506978"
    blue = "#435d88"
    teal = "#057163"
    orange = "#a65222"
    g = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 494" width="1000" height="494" role="img">',
        "<title>Delivery after 100 turns, and what a frozen reader can do after a restart</title>",
        '<rect width="1000" height="494" rx="16" fill="#f6f8f5"/>',
        '<g font-family="Inter, DejaVu Sans, sans-serif">',
    ]

    def label(x, y, value, size=16, bold=400, color=ink, anchor="start"):
        g.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{bold}">{value}</text>'
        )

    label(30, 45, "Can an agent recall a code after 100 other decisions?", 27, 700)
    label(
        30,
        76,
        "Delivery success across 16 training seeds. The dashed line is chance at 25%.",
        17,
        400,
        muted,
    )
    label(30, 128, "Learning to read", 22, 700)
    label(520, 128, "Choosing what to keep", 22, 700)
    label(30, 157, "Train on 100 moves, then test on new trips.", 16, 400, muted)
    label(520, 157, "Freeze the full Transformer. Restore four bytes.", 16, 400, muted)
    values = [
        ("GRU", "gru", blue),
        ("GRU with longer initial retention", "slow", blue),
        ("Full Transformer", "transformer", teal),
        ("Four-note Transformer", "notes", teal),
    ]
    picks = [
        ("Last four arrivals", "last", orange),
        ("Rank by attention", "trained", orange),
        ("Keep rare symbols", "rare", teal),
        ("Learn priorities from reward", "reward", teal),
    ]
    for side, items in enumerate([values, picks]):
        x = 30 + 490 * side
        for i, (name, key, col) in enumerate(items):
            v = (
                mean(take(scores, arm=key, stage="direct"), "gap100")
                if side == 0
                else mean(take(writers, writer=key), "success")
            )
            y = 195 + 62 * i
            label(x, y, name, 16, 500)
            label(
                x + 439,
                y,
                f"{v:.3%}" if v > 0.9999 else f"{v:.2%}",
                17,
                700,
                col,
                "end",
            )
            for value, color in [(1, "#dfe7e7"), (v, col)]:
                g.append(
                    f'<rect x="{x}" y="{y + 10}" width="{439 * value:.2f}" height="14" fill="{color}" rx="3"/>'
                )
            g.append(
                f'<path d="M{x + 109.75} {y + 6}v22" stroke="#112e38" stroke-width="2" stroke-dasharray="4 3"/>'
            )
    label(
        30,
        457,
        "Left   ·   Four notes precede the road.      Right   ·   Four notes are mixed among the road signs.",
        16,
        400,
        muted,
    )
    return "\n".join(g + ["</g></svg>", ""])


def export(root, out, scores, wr, names):
    (out / "comparison.svg").write_text(graphic(scores, wr))
    ids, notes, query, y = quartets(root)
    # Eight predetermined quartets spanning all four customers twice.
    rows = np.stack(
        [
            ids[np.flatnonzero(query[ids[:, 0]] == i % 4)[(37 * i + 13) % 256]]
            for i in range(8)
        ]
    )
    examples = {
        "seeds": s.SEEDS,
        "customers": query[rows[:, 0]].tolist(),
        "notes": notes[rows].tolist(),
        "ids": rows.tolist(),
        "options": [],
    }
    for folder, methods in [("retention", WRITERS), ("writer", EXTRA)]:
        src = root / folder
        saved = np.concatenate(
            [
                np.fromfile(src / f"memory-{seed}.bin", np.uint8).reshape(
                    s.GROUP, 4, s.TEST, 4
                )
                for seed in s.SEEDS[:: s.GROUP]
            ]
        )
        answers = np.load(src / "answers.npy")
        for i, key in enumerate(methods):
            data = take(wr, writer=key)
            rows_data = saved[:, i, rows, :]
            pred = answers[:, i, rows]
            examples["options"].append(
                {
                    "key": key,
                    "name": names[key],
                    "rate": round(mean(data, "success"), 7),
                    "saved": rows_data.tolist(),
                    "pred": pred.tolist(),
                }
            )
    assert (y[rows] == np.arange(4)).all()
    body = Path(__file__).with_name("template.html").read_text()
    (out / "explorer.html").write_text(
        body.replace("/*EXAMPLES*/", json.dumps(examples, separators=(",", ":")))
    )
