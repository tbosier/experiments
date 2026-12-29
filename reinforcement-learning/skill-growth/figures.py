"""Offline SVG summary and interactive per-game inspection, built from the same trial rows."""

import json
from pathlib import Path

import design as d
from courses import ROWS, TARGETS
from measure import mean, select

INK = "#192f39"
MUTED = "#536675"
PALETTE = ["#566574", "#4c83a3", "#146895", "#13506e", "#00765f", "#ad5524"]


def svg(summary, labels):
    marks = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="488" viewBox="0 0 1024 488" role="img">',
        "<title>Success before practice and capped cost on nine new games</title>",
        '<rect width="1024" height="488" fill="#fafaf7" rx="18"/>',
        '<g font-family="Inter, DejaVu Sans, sans-serif" fill="#192f39">',
    ]

    def label(x, y, s, size=16, weight=400, fill=INK, anchor="start"):
        marks.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{s}</text>'
        )

    def bar(x, y, w, c):
        marks.append(
            f'<rect x="{x}" y="{y}" width="{w:.2f}" height="18" fill="{c}" rx="3"/>'
        )

    label(32, 43, "How much practice does the next game need?", 27, 700)
    label(
        32,
        74,
        "Six students × nine games per row. The last two rows have the same preparation budget.",
        17,
        400,
        MUTED,
    )
    for x, heading in (
        (32, "Preparation"),
        (212, "Success before practice"),
        (536, "PPO updates charged"),
        (908, "Passes"),
    ):
        label(x, 118, heading, 17, 700)
    for i, (r, c) in enumerate(zip(summary[:6], PALETTE, strict=True)):
        y = 142 + i * 43
        if i == 4:
            marks.append(
                f'<rect x="16" y="{y - 11}" width="992" height="85" fill="#e5f1eb" rx="8"/>'
            )
        label(32, y + 15, labels[r["arm"]], 17, 700 if i >= 4 else 400)
        for x, f, caption in (
            (212, r["zero"], f"{r['zero']:.1%}"),
            (536, r["updates"] / d.GAME_UPDATES, f"{r['updates']:.1f}"),
        ):
            bar(x, y, 218, "#dde4e3")
            bar(x, y, 218 * f, c)
            label(x + 298, y + 15, caption, 17, 600, anchor="end")
        label(981, y + 15, f"{r['passed']}/54", 17, 600, anchor="end")
    label(
        32,
        426,
        "Passing requires 80% twice, checked every 16 updates. Misses cost 160 updates.",
        16,
        400,
        MUTED,
    )
    label(
        32,
        455,
        "One update is 8,192 actions. The bars exclude lesson costs. Shorter cost bars mean less practice.",
        15,
        400,
        MUTED,
    )
    return "\n".join(marks + ["</g></svg>", ""])


def charts(out, data, labels):
    (out / "learning.svg").write_text(svg(data["summary"], labels))
    records = []
    curves = {}
    for row in data["curve"]:
        curves.setdefault((row["game"], row["seed"], row["arm"]), []).append(
            round(row["val"], 7)
        )
    for r in data["trials"]:
        if r["arm"] in d.CONDITIONS:
            records.append(
                [
                    r["game"],
                    r["seed"],
                    d.CONDITIONS.index(r["arm"]),
                    r["zero"],
                    r["passed"],
                    r["charged"],
                    round(r["seconds"], 6),
                    r["final"],
                    r["pre_updates"],
                    curves[r["game"], r["seed"], r["arm"]],
                ]
            )
    windows = {}
    for t in [0, *TARGETS]:
        rows = select(data["context"], game=t) if t else data["context"]
        windows[t] = [
            round(mean(select(rows, window=k), "success"), 6)
            for k in (1, 2, 4, 8, 16, 32, 160)
        ]
    js = json.dumps(
        {
            "rows": records,
            "labels": [labels[a] for a in d.CONDITIONS],
            "colors": PALETTE,
            "games": {t: ROWS[t][0] for t in TARGETS},
            "windows": windows,
            "seeds": d.SEEDS,
        },
        separators=(",", ":"),
    )
    page = Path(__file__).with_name("viewer.html").read_text()
    (out / "explorer.html").write_text(page.replace("/*DATA*/", js))
