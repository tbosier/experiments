"""Verify the saved policies, starts, development choices and held-out outcomes."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORLDS = ("home", "gravity", "wind", "both", "weak")
SEEDS = range(41, 47)
STUDIES = ("flights", "approach", "router", "replicate")


def load(path):
    return json.loads(path.read_text())


def score(batch):
    hits = [sum(x[1] == "land" for x in v["episodes"]) for v in batch.values()]
    reward = sum(x[3] for v in batch.values() for x in v["episodes"])
    return sum(hits), min(hits), reward


def chosen(study, prefix, minimum=False):
    def key(name):
        total, worst, reward = score(study["dev"][name])
        return (worst, total, reward) if minimum else (total, worst, reward)

    return max((n for n in study["dev"] if n.startswith(prefix)), key=key)


def verify(sets, root):
    pilots = sets["flights"]
    for i, seed in enumerate(SEEDS):
        base = root / str(seed)
        scratch = base / "weak" / "scratch"
        d = load(scratch / "result.json")
        n = d["selected"] if d["selected"] is not None else d["limit"]
        for key, path in (
            ("sequence", base / "both" / "series" / "actor-8.safetensors"),
            ("scratch", scratch / f"actor-{n}.safetensors"),
        ):
            assert hashlib.sha256(path.read_bytes()).hexdigest() == pilots[key][i]
    assert chosen(pilots, "pilot-", True) == pilots["pilot"]
    assert chosen(pilots, "feedback-", True) == pilots["feedback"]
    assert chosen(sets["approach"], "slow-") == sets["approach"]["control"]
    assert chosen(sets["approach"], "adjust-") == sets["approach"]["adjust"]
    r = sets["router"]
    assert chosen(r, "gain-") == f"gain-{r['gain']}"
    assert r["grid"][r["gain"]] == sets["replicate"]["gains"]
    assert pilots["sequence"] == r["sequence"] == sets["replicate"]["sequence"]
    assert r["pilot"] == pilots["pilot"] == sets["approach"]["pilot"]
    assert r["control"] == sets["approach"]["control"]
    assert set(sets["replicate"]["test"]) == {
        f"{name}-{s}" for name in ("baseline", "coast", "correct") for s in SEEDS
    }


def details(sets):
    rows = []
    for study_id, study in enumerate(STUDIES):
        d = sets[study]
        for split in ("dev", "test"):
            n = ((16, 24, 48, 0) if split == "dev" else (128, 256, 512, 256))[study_id]
            for method, batch in d.get(split, {}).items():
                for w, values in batch.items():
                    first = (92 + study_id) * 1000000 + 10000 * WORLDS.index(w)
                    if split == "test" and study != "replicate":
                        first += 1000
                    runs = values["episodes"]
                    assert [t[0] for t in runs] == list(range(first, first + n))
                    assert all(1 <= t[2] <= 1000 for t in runs)
                    counts = Counter(x[1] for x in runs)
                    assert set(counts) <= {"land", "impact", "escape", "timeout"}
                    assert all(x[2] == 1000 for x in runs if x[1] == "timeout")
                    rows.append(
                        {
                            "study": study,
                            "split": split,
                            "method": method,
                            "world": w,
                            "n": n,
                            "land": counts["land"],
                            "impact": counts["impact"],
                            "escape": counts["escape"],
                            "timeout": counts["timeout"],
                            "center": sum(
                                x[1] == "land" and abs(x[4]) <= 0.2 for x in runs
                            ),
                            "mean_return": f"{sum(x[3] for x in runs) / n:.5f}",
                            "actions": sum(x[2] for x in runs),
                            "seconds": values["seconds"],
                            "routed_calm": values.get("calm"),
                        }
                    )
    return rows


def rate(batch, names, w):
    return np.array(
        [[x[1] == "land" for x in batch[name][w]["episodes"]] for name in names],
        dtype=float,
    )


def interval(diff):
    # Shared flights induce dependence across pilots. Resample the same starts together.
    means = diff.mean(axis=0)
    rng = np.random.default_rng(916)
    ix = rng.integers(len(means), size=(4000, len(means)))
    lo, hi = np.quantile(means[ix].mean(1) * 100, [0.025, 0.975])
    return f"{100 * means.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]"


def table(batch, methods):
    out = [
        "| Controller | Normal | Gravity | Wind | Both | Weak thrust |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, names in methods:
        cells = [
            f"{rate(batch, names, w).mean():.1%}" if w in batch[names[0]] else "—"
            for w in WORLDS
        ]
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    return out


def report(sets, rows):
    r = sets["replicate"]
    batch = r["test"]
    out = [
        "# Can a pilot use the motion it didn’t command?",
        "",
        "The last study froze a correction selected on one pilot, then ran all six saved pilots on 256 new starts per condition. Coast spends the first step without firing the engines. Correction uses the same opening. It adds a prediction of drift and spin to the inputs of the frozen policy.",
        "",
        "| World | Untouched | Coast | Corrected | Change vs coast, points [95%] | Pilots improved | Impacts¹ | Exits¹ | Timeouts¹ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for w in WORLDS:
        base, probe, fix = [
            rate(batch, [f"{name}-{s}" for s in SEEDS], w)
            for name in ("baseline", "coast", "correct")
        ]
        fail = [
            sum(
                row[event]
                for row in rows
                if row["study"] == "replicate"
                and row["method"].startswith("correct-")
                and row["world"] == w
            )
            for event in ("impact", "escape", "timeout")
        ]
        out.append(
            f"| {w} | {base.mean():.2%} | {probe.mean():.2%} | {fix.mean():.2%} | {interval(fix - probe)} | {int(((fix - probe).mean(axis=1) > 0).sum())}/6 | {fail[0]} | {fail[1]} | {fail[2]} |"
        )
    out += [
        "",
        "¹ Failure counts are for the corrected controller over 1,536 flights per row. Intervals resample the 256 shared starts 4,000 times, keeping the six pilots together. They condition on the saved policies. The same six pilots participated in initial screening. [Every method and failure count](scores.csv).",
        "",
        "## First screen · 128 fresh starts per world",
        "",
    ]
    first = sets["flights"]
    methods = [
        ("Scratch, selected or capped", [f"scratch-{s}" for s in SEEDS]),
        ("Sequence, individual average", [f"pilot-{s}" for s in SEEDS]),
    ]
    names = [
        first["pilot"],
        "mean",
        "mirror-41",
        "mirror-mean",
        "coast-mean",
        "coast-mirror-mean",
        first["feedback"],
    ]
    out += table(first["test"], methods + [(name, [name]) for name in names])
    diff = rate(first["test"], methods[1][1], "weak") - rate(
        first["test"], methods[0][1], "weak"
    )
    out += [
        "",
        f"Sequence minus scratch on weak thrust was {interval(diff)} percentage points. First-screen coast methods stop firing when a leg touches. The later coast experiments use a single idle step at the beginning.",
        "",
        "## Slower descent · 256 new starts per world",
        "",
        *table(
            sets["approach"]["test"],
            [(k, [k]) for k in ("original", "slow", "adjusted")],
        ),
        "",
        "## Controller selection · 512 new starts per world",
        "",
        *table(
            sets["router"]["test"],
            [(k, [k]) for k in ("baseline", "coast", "route", "correct", "both")],
        ),
        "",
        "Route uses the slower hand-built controller when the first coast suggests calm air. Correct keeps the neural policy and adjusts for unexpected drift and spin. Both combines these changes. The first coast rule often missed calm air.",
        "",
        "## Time spent running these comparisons",
        "",
        "| Study | Development flights | Dev actions | Dev s | Test flights | Test actions | Test s | Total s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for study, d in sets.items():
        parts = []
        for split in ("dev", "test"):
            items = [r for r in rows if r["study"] == study and r["split"] == split]
            parts.extend(
                [
                    f"{sum(i['n'] for i in items):,}",
                    f"{sum(i['actions'] for i in items):,}",
                    f"{sum(i['seconds'] for i in items):.2f}",
                ]
            )
        out.append(
            f"| {study} | " + " | ".join(parts) + f" | {d['total_seconds']:.2f} |"
        )
    out += [
        "",
        f"The four completed Mac runs took {sum(v['total_seconds'] for v in sets.values()):.2f} s for {sum(r['n'] for r in rows):,} flights including development. These timings cover the serial game, inference and selection work. They exclude setup, failed launches, trace inspection and the [original GPU training](../adaptation/REPORT.md). All new methods used zero additional gradient updates.",
    ]
    return "\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=HERE)
    p.add_argument(
        "--actors", type=Path, default=HERE.parent / "adaptation" / "results"
    )
    p.add_argument("--out", type=Path, default=HERE)
    a = p.parse_args()
    sets = {n: load(a.root / f"{n}.json") for n in STUDIES}
    verify(sets, a.actors)
    rows = details(sets)
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (a.out / "REPORT.md").write_text(report(sets, rows))
    print(f"Verified {sum(r['n'] for r in rows):,} flights in {len(rows)} groups.")


if __name__ == "__main__":
    main()
