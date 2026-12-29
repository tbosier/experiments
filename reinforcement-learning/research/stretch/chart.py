"""Rebuild the validation and held-out distance panels using only saved data."""

import argparse
import json
from pathlib import Path

import numpy as np

FRESH = "#bf472d"
LESSON = "#007469"
FROZEN = "#594fbb"
FEEDBACK = "#202d43"


def chart(root, seeds):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 424" width="1060" height="424">',
        "<title>Stretch 3 reaching in MuJoCo Warp</title>",
        '<rect width="1060" height="424" rx="12" fill="#fcfbf7"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#1e293b">',
    ]

    def label(x, y, text, size=14, weight=400, anchor="start", color="#1e293b"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}"'
            f' text-anchor="{anchor}" fill="{color}">{text}</text>'
        )

    def path(points, color, weight=3, dash="none"):
        coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        svg.append(
            f'<polyline points="{coords}" stroke="{color}" stroke-width="{weight}"'
            f' stroke-linejoin="round" stroke-dasharray="{dash}" fill="none"/>'
        )

    def key(x, y, name, color, dash="none"):
        path([(x, y - 5), (x + 24, y - 5)], color, 3, dash)
        label(x + 31, y, name, 13, 600, color=color)

    def axes(x0, title, subtitle, bottom, maximum, ticks):
        label(x0 - 40, 34, title, 20, 700)
        label(x0 - 40, 58, subtitle)
        for value in range(5):
            y = 344 - value * 51
            path([(x0, y), (x0 + 420, y)], "#d6dcd9", 1)
            label(x0 - 12, y + 5, f"{value * maximum / 4:g}", 13, anchor="end")
        for value in ticks:
            x = x0 + 420 * value / ticks[-1]
            label(x, 369, f"{value:g}", 13, anchor="middle")
        label(x0 + 210, 403, bottom, 15, 600, "middle")

    axes(
        68,
        "How much practice did it take?",
        "Mean validation success (%)",
        "Total PPO updates, including the lesson",
        100,
        range(0, 49, 8),
    )
    key(40, 91, "Fresh PPO, longer follow-up", FRESH)
    key(40, 115, "Eight near-target updates, then far targets", LESSON)
    path([(68, 160.4), (488, 160.4)], "#94a3b8", 1.4, "4 5")
    label(488, 179, "90% check", 12, 500, "end", "#526073")
    for arm, color, shift in [("extended", FRESH, 0), ("transfer", LESSON, 8)]:
        scores = []
        for seed in seeds:
            folder = root / str(seed)
            if arm == "extended":
                checks = json.loads((folder / "extended/metrics.json").read_text())[
                    "validation"
                ]
            else:
                checks = json.loads((folder / "metrics.json").read_text())["training"][
                    arm
                ]["validation"]
            scores.append([c["successes"] / 128 for c in checks])
        points = [
            (68 + (2 * i + shift) * 420 / 48, 344 - p * 204)
            for i, p in enumerate(np.mean(scores, axis=0))
        ]
        path(points, color)
        for x, y in points:
            svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="{color}"/>')

    axes(
        595,
        "How close did the gripper get?",
        "Mean 3-D error on held-out far targets (cm)",
        "Seconds of simulated time",
        20,
        [0, 0.2, 0.4, 0.6, 0.8, 1, 1.2, 1.4],
    )
    key(555, 91, "Fresh PPO, 16 updates", FRESH)
    key(555, 115, "Lesson + 8 updates", LESSON)
    key(805, 91, "Lesson alone", FROZEN, "6 4")
    key(805, 115, "Proportional control", FEEDBACK, "2 4")
    for name, color, dash in [
        ("scratch_16", FRESH, "none"),
        ("transfer_0", FROZEN, "6 4"),
        ("transfer_8", LESSON, "none"),
        ("proportional", FEEDBACK, "2 4"),
    ]:
        distances = []
        for seed in seeds:
            with np.load(root / str(seed) / "trials.npz") as records:
                distances.append(np.linalg.norm(records[name + "_errors"], axis=2))
        avg = np.mean(distances, axis=(0, 1))
        path(
            [(595 + 30 * i, 344 - d * 1020) for i, d in enumerate(avg)], color, 3, dash
        )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("results"))
    cli.add_argument("--seeds", nargs="+", type=int, default=range(301, 307))
    cli.add_argument("--out", type=Path, default=Path("reaching.svg"))
    args = cli.parse_args()
    args.out.write_text(chart(args.root, args.seeds))
