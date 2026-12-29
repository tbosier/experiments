"""Offline charts for timing and service at the three measured budgets."""

import json
from pathlib import Path

import design as d
import measure as a
from tables import METHODS, NAMES, avg, take


def chart(tables):
    ink = "#14333e"
    muted = "#46636c"
    green = "#007768"
    amber = "#c57a28"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="455" viewBox="0 0 1000 455" role="img">',
        "<title>Warm training time and the share of 30-warehouse networks clearing both service targets</title>",
        '<rect width="1000" height="455" fill="#f4f7f3" rx="14"/>',
        '<g font-family="DejaVu Sans, sans-serif">',
    ]

    def text(x, y, s, fs=14, c=ink, w=400):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{fs}" fill="{c}" font-weight="{w}">{s}</text>'
        )

    def bar(x, y, width, height, c):
        parts.append(
            f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="{height}" fill="{c}" rx="3"/>'
        )

    text(26, 42, "Does small-scale practice help with 30 warehouses?", 26, ink, 700)
    text(
        26,
        73,
        "16 paired seeds on one RTX 5090. Each method has 1,730 learned parameters or uses a fixed rule.",
        16,
        muted,
    )
    text(26, 127, "Time to meet service and cost targets", 19, ink, 700)
    text(523, 127, "Businesses meeting both service targets", 19, ink, 700)
    bar(26, 151, 14, 14, amber)
    text(46, 163, "Earlier lesson", 14, muted)
    bar(183, 151, 14, 14, green)
    text(203, 163, "New training and validation", 14, muted)
    text(523, 163, "Equal validation budget, new test businesses", 15, muted)
    for i, arm in enumerate(d.ARM):
        rows = take(tables["trials"], arm=arm)
        x = 26
        y = 205 + 67 * i
        text(x, y, NAMES[arm], 15, ink, 600)
        lesson = avg(rows, "prior_s") * 1000
        new = avg(rows, "seconds") * 1000
        bar(x, y + 9, lesson * 2.1, 19, amber)
        bar(x + lesson * 2.1, y + 9, new * 2.1, 19, green)
        text(x + (lesson + new) * 2.1 + 10, y + 24, f"{lesson + new:.1f} ms", 15)
    for i, arm in enumerate(METHODS):
        y = 209 + 37 * i
        text(523, y, NAMES[arm])
        rate = avg(take(tables["service"], arm=arm, budget=1.0), "network_pass")
        bar(690, y - 14, 214, 17, "#e1e9e5")
        bar(690, y - 14, 214 * rate, 17, green if arm in d.ARM else "#60788a")
        text(913, y, f"{rate:.1%}", 15, ink, 600)
    text(
        26,
        407,
        "Timing uses the first qualifying checkpoint. The separate service test selects from all checkpoints.",
        15,
        muted,
    )
    text(
        26,
        431,
        "Each network must fill 99% of units and deliver 98% on time. Each test uses 2,048 networks.",
        15,
        muted,
    )
    return "\n".join(parts + ["</g></svg>", ""])


def explorer(tables):
    values = []
    for arm in METHODS:
        blocks = []
        for budget in a.BUDGETS:
            rows = take(tables["service"], budget=budget, arm=arm)
            blocks.append(
                [
                    {
                        key: round(float(r[key]), 8)
                        for key in (
                            "seed",
                            "fill",
                            "on_time",
                            "short_lines",
                            "network_pass",
                            "purchase",
                            "storage",
                            "freight",
                            "cost",
                        )
                    }
                    for r in rows
                ]
            )
        values.append({"label": NAMES[arm], "budgets": blocks})
    phases = {}
    for arm in d.ARM:
        rows = take(tables["trials"], arm=arm)
        phases[NAMES[arm]] = [
            {
                key: round(float(r[key]), 8)
                for key in (
                    "seconds",
                    "prior_s",
                    "prior_updates",
                    "updates",
                    "new_days",
                )
            }
            for r in rows
        ]
    blob = json.dumps([phases, values], separators=(",", ":"))
    return (
        Path(__file__)
        .with_name("template.html")
        .read_text()
        .replace("/*REPORT*/", blob)
    )
