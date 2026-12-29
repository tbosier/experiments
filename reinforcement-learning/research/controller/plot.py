"""Paired landing changes. One circle per fixed pilot or seed-matched pilot pair."""

import argparse
import csv
from pathlib import Path


def plot(source):
    with source.open() as f:
        values = {(r["worlds"], r["arm"], r["against"]): r for r in csv.DictReader(f)}
    items = [
        ("Steering reversed", "reverse"),
        ("Reversed with one tick of lag", "combined"),
        ("Reversed with two ticks of lag", "two"),
        ("Steering restored after 65 ticks", "restore"),
        ("Weak engine", "weak"),
        ("Weak engine and reversed steering", "weak_swap"),
    ]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 525" role="img" aria-labelledby="title desc">',
        '<title id="title">Changes in LunarLander success, in percentage points</title>',
        '<desc id="desc">All six pilots benefit from steering correction. For weak thrust, individual differences between prior training and scratch vary widely. Five of six favor scratch after steering reversal.</desc>',
        '<rect width="980" height="525" rx="16" fill="#f6f8fa"/>',
        '<g font-family="system-ui,sans-serif" fill="#192a39">',
    ]

    def label(x, y, t, size=14, weight=400, anchor="start", c="#192a39"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{c}">{t}</text>'
        )

    def pos(d):
        return round(560 + 4.55 * d, 2)

    label(26, 40, "How much did landing rates change?", 25, 720)
    label(
        26,
        68,
        "Each dot represents a pilot or a pair of pilots with the same training seed. The black diamond marks the mean.",
        15,
    )
    label(
        26, 112, "Adding the three-reading rule to the same pilot", 18, 680, c="#006965"
    )
    label(
        26,
        340,
        "Prior training compared with training from scratch, both using the rule",
        18,
        680,
        c="#78452f",
    )
    for n in range(-40, 61, 20):
        x = pos(n)
        for top, bottom in [(130, 300), (353, 444)]:
            svg.append(
                f'<path d="M{x} {top}V{bottom}" stroke="{"#8294a4" if n == 0 else "#d5dfe5"}" stroke-width="{1.7 if n == 0 else 1}"/>'
            )
        label(x, 468, str(n) if n <= 0 else f"+{n}", 13, 520, "middle", "#455668")
    for i, (t, w) in enumerate(items):
        key = (w, "three", "drift" if i < 4 else "scratch_three")
        row = values[key]
        y = [148, 193, 238, 283, 375, 421][i]
        label(26, y + 5, t, 15)
        color = "#007875" if i < 4 else "#a65024"
        for seed in range(41, 47):
            cx = pos(float(row[str(seed)]))
            offsets = [
                [-8, 2, 9, -3, 7, -10],
                [-11, 1, 9, -4, 10, 0],
                [-10, 2, 9, -4, 12, -5],
            ]
            cy = y + offsets[max(0, i - 3)][seed - 41]
            svg.append(
                f'<circle cx="{cx}" cy="{cy}" r="5.5" fill="{color}" stroke="#fff" stroke-width="1"><title>Seed {seed}, {float(row[str(seed)]):+.2f} points</title></circle>'
            )
        gain = float(row["gain_pp"])
        svg.append(
            f'<path d="M{pos(gain)} {y - 9}l8 9-8 9-8-9Z" fill="#152738" stroke="#fff" stroke-width="1.5"/>'
        )
        label(952, y + 6, f"{gain:+.1f}", 18, 700, "end")
    label(607, 500, "Change in landing success (percentage points)", 15, 550, "middle")
    return "\n".join(svg + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, default=Path("."))
    d = p.parse_args().dir
    (d / "comparison.svg").write_text(plot(d / "paired.csv"))
