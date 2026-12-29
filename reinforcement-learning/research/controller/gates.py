"""Rebuild advancement decisions with the standard library."""

import csv
import gzip
import json
import statistics as stats
import sys
from collections import defaultdict
from pathlib import Path


def groups(root, stage):
    cells = defaultdict(list)
    with gzip.open(root / f"{stage}.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            for col in r.keys() - {"world", "arm", "reward", "final_x", "outcome"}:
                r[col] = int(r[col])
            cells[r["world"], r["arm"]].append(r)
    return dict(cells)


def landing(rows):
    return 100 * stats.mean(r["outcome"] == "land" for r in rows)


def pct(rows, key):
    return 100 * stats.mean(r[key] for r in rows)


def lag(r, end, start):
    return r[end] - r[start] if r[end] >= r[start] >= 0 else float("inf")


def delay(rows):
    return stats.median(lag(r, "correct_after_cue", "first_cue") for r in rows)


def main_rate(cells, arm):
    return stats.mean(landing(cells[w, arm]) for w in ("reverse", "combined"))


def screen(cells):
    return main_rate(cells, "known") - main_rate(cells, "drift") >= 10


def qualifies(cells, arm):
    return all(pct(cells[w, arm], "flipped") <= 1 for w in ("wind", "late")) and all(
        delay(cells[w, arm]) <= 24 for w in ("reverse", "combined")
    )


def select(cells):
    # Escalate complexity only for a five-point primary gain over simpler options.
    selected = None
    best = main_rate(cells, "drift")
    for arm in ("three", "best", "vote"):
        rate = main_rate(cells, arm)
        if qualifies(cells, arm) and rate - best >= 5:
            selected = arm
        best = max(best, rate)
    return selected


def select_filter(cells):
    cheap = main_rate(cells, "three")
    rolling = max(main_rate(cells, a) for a in ("best", "vote"))
    selected = None
    for arm in ("hmm", "imm"):
        rate = main_rate(cells, arm)
        if (
            qualifies(cells, arm)
            and rate - cheap >= 5
            and rate - rolling >= 3
            and (selected is None or rate - main_rate(cells, selected) >= 3)
        ):
            selected = arm
    return selected


WORLDS = (
    "reverse",
    "combined",
    "wind",
    "late",
    "restore",
    "two",
    "home",
    "weak",
    "weak_swap",
)


def schedule(stage, root, winner):
    if stage == "screen":
        designs = [(WORLDS[:2], ["drift", "known"], 64)]
        base = 172000000
    elif stage == "dev":
        designs = [(WORLDS[:5], ["drift", "known", "three", "best", "vote"], 96)]
        base = 173000000
    elif stage == "pair":
        designs = [(WORLDS[:5], [winner], 96)]
        base = 173000000
    elif stage == "fresh":
        designs = [
            (WORLDS[:2], ["three", winner], 512),
            (("home", "wind", "late"), ["three", winner], 128),
        ]
        base = 177000000
    elif stage == "filters":
        designs = [(WORLDS[:5], ["hmm", "imm"], 96)]
        base = 173000000
    elif stage == "confirm":
        designs = [
            (WORLDS[:2], [winner], 512),
            (("home", "wind", "late", "restore", "two"), [winner], 128),
        ]
        base = 175000000
    elif stage == "transfer":
        designs = [(("weak", "weak_swap"), [winner], 128)]
        base = 176000000
    elif stage == "test":
        controls = ["drift", "three", "best", "vote"]
        arms = controls[: controls.index(winner) + 1]
        designs = [
            (WORLDS[:2], arms + ["known"], 512),
            (("home", "wind", "late", "restore", "two"), ["drift", winner], 128),
        ]
        base = 175000000
    else:
        designs = [
            (("weak", "weak_swap"), ["drift", winner] if winner else ["drift"], 128)
        ]
        base = 176000000
    for worlds, arms, count in designs:
        for w in worlds:
            for slot in range(6):
                for arm in arms:
                    for scratch in (
                        [False, True] if stage in ("context", "transfer") else [False]
                    ):
                        yield (
                            root,
                            scratch,
                            slot,
                            arm,
                            w,
                            base + 10000 * WORLDS.index(w),
                            count,
                        )


def select_pair(cells, rule):
    rate = main_rate(cells, rule)
    return (
        qualifies(cells, rule)
        and rate - main_rate(cells, "three") >= 5
        and all(rate - main_rate(cells, arm) >= 3 for arm in ("best", "vote"))
    )


def allow(out, stage, winner):
    """Stop advancement when a prior gate was missed or a different method won."""
    if stage == "screen":
        if winner is not None:
            raise ValueError("The screen takes no winner")
        return
    if not screen(groups(out, "screen")):
        raise ValueError("Insufficient headroom to start A")
    if stage == "dev":
        return
    dev = groups(out, "dev")
    if stage in ("test", "context"):
        if winner is None or winner != select(dev):
            raise ValueError("Use the qualifying original method")
    elif stage in ("filters", "confirm", "transfer"):
        if (
            main_rate(dev, "known")
            - max(main_rate(dev, a) for a in ("three", "best", "vote"))
            < 3
        ):
            raise ValueError("Insufficient headroom for a filter")
        if stage != "filters" and (
            winner is None or winner != select_filter(dev | groups(out, "filters"))
        ):
            raise ValueError("No qualifying filter with this name")
    elif stage in ("pair", "fresh"):
        trace = json.loads((out / "trace.json").read_text())
        if winner is None or trace["pick"] != winner:
            raise ValueError("Use the qualifying first-response rule")
        if stage == "fresh" and not select_pair(dev | groups(out, "pair"), winner):
            raise ValueError("First-response method missed the development threshold")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    assert screen(groups(root, "screen"))
    cells = groups(root, "dev")
    for w, a in cells:
        r = cells[w, a]
        print(
            w,
            a,
            len(r),
            f"{landing(r):.2f}",
            f"flip {pct(r, 'flipped'):.2f}%",
            delay(r),
        )
    print("Eligible", [a for a in ("three", "best", "vote") if qualifies(cells, a)])
    print("Advance", select(cells))

    if (root / "filters.csv.gz").exists():
        extra = groups(root, "filters")
        cells.update(extra)
        for (w, a), r in extra.items():
            print(
                w,
                a,
                len(r),
                f"{landing(r):.2f}",
                f"flip {pct(r, 'flipped'):.2f}%",
                delay(r),
            )
        print("Advance filter", select_filter(cells))
