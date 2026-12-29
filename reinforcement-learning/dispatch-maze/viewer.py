"""Validation curves and a self-contained replay of recorded trajectories."""

import json
from itertools import permutations
from pathlib import Path

import numpy as np
import protocol as d

ROOT = Path(__file__).resolve().parent


def graphic(curves):
    ink = "#183438"
    quiet = "#516c71"
    palette = {"scratch": "#b4482b", "reader": "#007463"}
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 470" width="1000" height="470" role="img" aria-labelledby="t desc">',
        '<title id="t">Learning the dispatch maze</title>',
        '<desc id="desc">Validation success on new routes as the agents gain experience. Reusing the note reader gives an early lead, especially with rewards only at stops.</desc>',
        '<rect width="1000" height="470" rx="18" fill="#f5f7f2"/>',
        '<g font-family="Inter, DejaVu Sans, sans-serif">',
    ]

    def label(x, y, s, size=14, col=quiet, bold=400, anchor="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{bold}" fill="{col}">{s}</text>'
        )

    label(32, 45, "Learning to make four deliveries", 27, ink, 700)
    label(32, 76, "Mean validation success over 16 seeds", 17)
    for i, (name, col) in enumerate(palette.items()):
        x = 635 + i * 151
        parts.append(
            f'<rect x="{x}" y="35" width="24" height="5" rx="2" fill="{col}"/>'
        )
        label(x + 32, 43, ["Scratch", "Old reader"][i], 17, col, 650)
    for i, (game, title) in enumerate(
        [("freight", "Progress and stop rewards"), ("events", "Only stop rewards")]
    ):
        x = 72 + 485 * i
        label(x, 126, title, 19, ink, 650)
        for k in [0, 25, 50, 75, 90, 100]:
            y = 368 - 2.2 * k
            color = "#80948a" if k == 90 else "#d1dbd5"
            dash = "5 4" if k == 90 else "none"
            parts.append(
                f'<path d="M{x} {y:.1f}h395" stroke="{color}" stroke-dasharray="{dash}"/>'
            )
            label(x - 10, f"{y + 5:.1f}", str(k) + "%", 13, anchor="end")
        for k in range(5):
            label(x + 98.75 * k, 393, str(128 * k), 14, anchor="middle")
        for name, col in palette.items():
            data = np.array(
                [
                    r["validation"]
                    for r in curves
                    if r["game"] == game and r["arm"] == name
                ]
            ).reshape(len(d.SEEDS), -1)
            means = data.mean(axis=0)
            points = " ".join(
                f"{x + 395 * k / (len(means) - 1):.2f},{368 - 220 * value:.2f}"
                for k, value in enumerate(means)
            )
            parts.append(
                f'<polyline points="{points}" fill="none" stroke="{col}" stroke-width="3.5" stroke-linejoin="round"/>'
            )
            parts.append(
                f'<circle cx="{x + 395}" cy="{368 - 220 * means[-1]:.2f}" r="4.5" fill="{col}"/>'
            )
    label(
        500,
        440,
        "New-game PPO updates  ·  8,192 actions each  ·  dashed line at 90%",
        17,
        ink,
        500,
        "middle",
    )
    return "\n".join([*parts, "</g></svg>", ""])


def explorer(root, chart):
    n = 32
    books = list(permutations(range(4)))
    with np.load(root / "layouts.npz") as data:
        layouts = []
        for i in range(-d.TEST, -d.TEST + n):
            m = {
                k: data[k][i].tolist()
                for k in ("gates", "docks", "start", "orders", "pickups")
            }
            m["book"] = books[data["book"][i]]
            m["opt"] = int(data["extended"][i].sum())
            layouts.append(m)
    runs = {}
    for mode in (d.FREIGHT, d.EVENTS):
        for arm in d.TRIALS[mode]:
            for first in d.SEEDS[:: d.GROUP]:
                folder = root / "main" / str(first) / d.NAMES[mode] / arm
                with np.load(folder / "data.npz") as z:
                    steps = z["index"] * d.BLOCK
                    for stage in ("before", "selected", "end"):
                        stats = z[stage]
                        moves = z[stage + "_moves"]
                        for j in range(d.GROUP):
                            cases = []
                            for k in range(n):
                                _, ticks, stops, blocked = stats[j, k].tolist()
                                if ticks > moves.shape[-1]:
                                    raise ValueError("Short trace")
                                actions = "".join(
                                    map(str, moves[j, k, :ticks].tolist())
                                )
                                cases.append([actions, stops, blocked])
                            count = {
                                "before": 0,
                                "selected": int(steps[j]),
                                "end": d.LIMIT,
                            }[stage]
                            runs[f"{d.NAMES[mode]}-{arm}-{first + j}-{stage}"] = [
                                count,
                                round(float(stats[j, :, 0].mean() * 100), 2),
                                cases,
                            ]
    packed = json.dumps({"maps": layouts, "runs": runs}, separators=(",", ":"))
    html = (ROOT / "template.html").read_text()
    return html.replace("<!--CURVES-->", chart).replace("/*DATA*/", packed)
