"""Accessible static chart of the main and independent experiments."""

import design as d
from tables import avg, take


def chart(sets):
    ink = "#142e3c"
    muted = "#526975"
    teal = "#00715f"
    orange = "#b44e24"
    paper = "#f5f7f4"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="490" viewBox="0 0 1000 490" role="img">',
        "<title>LunarLander from scratch and after control practice</title>",
        "<desc>Total training times for four methods and held-out landing rates after half and full control practice.</desc>",
        f'<rect width="1000" height="490" rx="14" fill="{paper}"/>',
        '<g font-family="DejaVu Sans, sans-serif">',
    ]

    def text(x, y, s, size=15, col=ink, weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{col}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}">{s}</text>'
        )

    def rect(x, y, width, height, col):
        svg.append(
            f'<rect x="{x}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" fill="{col}" rx="3"/>'
        )

    text(30, 45, "Does modeling the engines help a pilot learn?", 29, weight=700)
    text(30, 79, "LunarLander-v3", 17, muted)
    for i, (label, col) in enumerate(
        (("Ordinary PPO", teal), ("PPO with engine effects", orange))
    ):
        x = 500 + i * 192
        rect(x, 66, 17, 14, col)
        text(x + 25, 79, label, 16)
    text(30, 136, "Training time through first pass or cap", 20, weight=700)
    text(30, 164, "Six matched seeds. Includes both lessons when used.", 14, muted)
    text(553, 136, "Landing with no further practice", 20, weight=700)
    text(553, 164, "16 new pairs, tested directly after the lessons.", 14, muted)
    scale = 262 / max(avg(take(sets["trials"], arm=a), "total_s") for a in d.ARMS[:4])
    for i, arm in enumerate(d.ARMS[:4]):
        q = take(sets["trials"], arm=arm)
        y = 207 + i * 51
        total = avg(q, "total_s")
        text(
            30,
            y,
            ["Scratch PPO", "Scratch effect", "PPO lessons", "Effect lessons"][i],
            15,
        )
        rect(158, y - 16, total * scale, 19, (teal, orange)[i % 2])
        text(f"{168 + total * scale:.2f}", y, f"{total:.2f} s", 15, weight=600)
    for t in (0, 50, 100):
        y = 378 - 1.74 * t
        text(600, y + 5, str(t) + "%", 13, muted, anchor="end")
        svg.append(f'<path d="M610 {y:.1f}h350" stroke="#c1d1cc"/>')
    for i, phase in enumerate(("half", "full")):
        x = 634 + i * 175
        for k, kind in enumerate(d.LEARNERS):
            share = avg(take(sets["holdout"], kind=kind, stage=phase), "land")
            height = 174 * share
            rect(x + 65 * k, 378 - height, 60, height, (teal, orange)[k])
            text(
                x + 30 + 65 * k,
                f"{370 - height:.1f}",
                f"{share:.1%}",
                15,
                weight=600,
                anchor="middle",
            )
        text(x + 62, 401, ["12 updates", "24 updates"][i], 15, anchor="middle")
    text(
        30,
        441,
        "The left panel includes full-task training. The right panel fixes the number of updates per specialist.",
        15,
        muted,
    )
    text(
        30,
        466,
        "Timings exclude setup and validation. See the report for the scratch baseline and uncertainty intervals.",
        15,
        muted,
    )
    return "\n".join([*svg, "</g></svg>", ""])
