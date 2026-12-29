"""Rebuild advancement decisions with the standard library."""

import csv
import gzip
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
        if qualifies(cells, arm) and rate - cheap >= 5 and rate - rolling >= 3:
            if selected is None or rate - main_rate(cells, selected) >= 3:
                selected = arm
    return selected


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
