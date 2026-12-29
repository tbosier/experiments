"""A local dashboard driven entirely by the measured trials and sampled paths."""

import json
from pathlib import Path

import numpy as np
from measure import LABELS, NAMES, SEEDS, TASKS, read


def render(root, data, dest):
    paths = {}
    for seed in SEEDS:
        folder = root / str(seed) / "wiring"
        raw = read(folder / "result.json")
        result = {}
        with np.load(folder / "flights.npz") as f:
            for pattern, r in raw.items():
                trips = []
                for i, (actual, guess) in enumerate(
                    zip(r["map"], r["infer"]["estimated"], strict=True)
                ):
                    trip = {"truth": actual, "guess": guess}
                    for mode in ("frozen", "probe", "infer"):
                        score, n, ok = r[mode]["scores"][i]
                        trace = f[f"{pattern}_{mode}_{i}"]
                        assert len(trace) == (n + 1) // 2 and np.isfinite(trace).all()
                        xy = np.rint(trace[:, [0, 1, 4]] * 1000).astype(int)
                        trip[mode] = {
                            "r": round(score),
                            "n": int(n),
                            "ok": int(ok),
                            "p": xy.tolist(),
                        }
                    trips.append(trip)
                result[pattern] = trips
        paths[seed] = result
    blob = {
        "labels": NAMES,
        "tasks": {k: LABELS[k] for k in TASKS[1:]},
        "trials": data["trials"],
        "wiring": data["wiring"],
        "paths": paths,
    }
    template = Path(__file__).with_name("viewer.html").read_text()
    dest.write_text(
        template.replace(
            "/*BUNDLE*/null", json.dumps(blob, separators=(",", ":"), allow_nan=False)
        )
    )


def graphic(data):
    from measure import mean, take

    q = take(data["trials"], task="weak")
    labels = [
        ("scratch", "Scratch PPO"),
        ("scratch_effect", "Scratch effect PPO"),
        ("direct", "Home PPO"),
        ("direct_effect", "Home effect PPO"),
        ("plain_to_effect", "Home PPO → effect"),
        ("effect_to_plain", "Home effect → PPO"),
        ("series", "Sequence PPO"),
        ("series_effect", "Sequence effect"),
        ("sleep", "Sequence + sleep"),
        ("sleep_effect", "Seq. effect + sleep"),
        ("mixed", "Mixed PPO"),
    ]
    ink = "#123044"
    muted = "#506978"
    teal = "#007965"
    orange = "#bc5821"
    pale = "#8da9bd"
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="709" viewBox="0 0 1050 709" role="img">',
        "<title>Transfer when the main engine loses 18% of its impulse</title>",
        "<desc>Landing success before training, warm training time split by stage and validation pass counts for six matched pilots.</desc>",
        '<rect width="1050" height="709" rx="14" fill="#f7f7f1"/>',
        '<g font-family="DejaVu Sans,sans-serif">',
    ]

    def label(x, y, text, font=16, weight=400, fill=ink, anchor="start"):
        lines.append(
            f'<text x="{x}" y="{y}" fill="{fill}" font-size="{font}" font-weight="{weight}" text-anchor="{anchor}">{text}</text>'
        )

    def box(x, y, w, h, color):
        lines.append(
            f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{color}"/>'
        )

    label(30, 47, "What carries over to a weaker engine?", 31, 700)
    label(
        30,
        81,
        "LunarLander-v3    /    18% less main thrust    /    6 training seeds    /    32 test starts per seed",
        16,
        400,
        muted,
    )
    label(30, 130, "Earlier practice", 18, 700)
    label(242, 130, "First-flight landings", 18, 700)
    label(579, 130, "Training time", 18, 700)
    label(972, 130, "Pass", 18, 700)
    label(30, 156, "Method", 14, 400, muted)
    label(242, 156, "Before any new updates", 14, 400, muted)
    for x, col, txt in [
        (579, pale, "Earlier"),
        (676, orange, "New"),
        (794, ink, "Total seconds"),
    ]:
        if col != ink:
            box(x, 145, 12, 12, col)
        label(x + (0 if col == ink else 18), 156, txt, 14, 400, muted)
    label(974, 156, "of 6", 14, 400, muted)
    scale = 260 / max(mean(take(q, arm=a), "total_s") for a, _ in labels)
    for i, (a, name) in enumerate(labels):
        r = take(q, arm=a)
        y = 193 + i * 42
        if i in (0, 2, 6, 10):
            box(30, y - 22, 984, 1, "#d0dcd7")
        label(30, y + 7, name)
        box(242, y - 8, 221, 17, "#dfece6")
        box(242, y - 8, 221 * mean(r, "zero"), 17, teal)
        label(532, y + 7, f"{mean(r, 'zero'):.1%}", 16, 600, ink, "end")
        w = scale * mean(r, "prior_s")
        box(579, y - 8, w, 17, pale)
        box(579 + w, y - 8, scale * mean(r, "new_s"), 17, orange)
        label(915, y + 7, f"{mean(r, 'total_s'):.2f} s", 16, 600, ink, "end")
        label(993, y + 7, str(sum(k["passed"] for k in r)), 16, 600, ink, "middle")
    label(
        30,
        664,
        "Clock stops at the first validation pass or 96 updates. Compare pass counts alongside times.",
        15,
        400,
        muted,
    )
    label(
        30,
        688,
        "Earlier time includes the control lessons. Setup, curriculum design and evaluation are separate.",
        15,
        400,
        muted,
    )
    return "\n".join([*lines, "</g></svg>", ""])
