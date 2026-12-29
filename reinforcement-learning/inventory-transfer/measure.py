"""Thresholds, summary statistics and paired calculations on saved arrays."""

import hashlib
import json
from pathlib import Path

import design as d
import numpy as np


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")


def read(path):
    return json.loads(Path(path).read_text())


def stats(total):
    a = np.asarray(total, np.float64)
    demand, lost, late, lines, partial, buy, rent, truck, _, units, backup, _ = (
        np.moveaxis(a, -1, 0)
    )
    return {
        "fill": 1 - lost / demand,
        "on_time": 1 - (lost + late) / demand,
        "late": late / demand,
        "short_lines": partial / lines,
        "purchase": buy / units,
        "storage": rent / units,
        "freight": truck / units,
        "cost": (buy + rent + truck) / units,
        "backup": backup / demand,
    }


def pooled(cases):
    return stats(cases.sum(-2, dtype=np.float64))


def service(panel):
    rates = stats(panel)
    return ((rates["fill"] >= d.FILL) & (rates["on_time"] >= d.ONTIME)).all(axis=-1)


def choose(grid, panels):
    cost = pooled(panels)["cost"]
    ok = service(panels)
    ids = {}
    for name, allowed in (
        ("standard", grid[:, 3] == 0),
        ("adaptive", np.ones(len(grid), bool)),
    ):
        assert (ok & allowed).any()
        ids[name] = int(np.argmin(np.where(ok & allowed, cost, np.inf)))
    return ids


def stopping(panels, limit):
    good = service(panels)
    costs = pooled(panels)["cost"]
    passed = good & (costs <= limit)

    def first(x):
        return int(np.argmax(x) if x.any() else len(x) - 1)

    best = (
        int(np.argmin(np.where(good, costs, np.inf))) if good.any() else len(good) - 1
    )
    return {
        "service": first(good),
        "stop": first(passed),
        "best": best,
        "hit": bool(passed.any()),
        "qualified": bool(good.any()),
    }


# Exploratory service comparison. Select using only the original validation panels.
BUDGETS = (1.0, 1.02, 1.05)
FRESH = 871033


def covered(raw):
    q = stats(raw)
    return (q["fill"] >= d.FILL) & (q["on_time"] >= d.ONTIME)


def coverage_choice(panels, hits, limit, eligible=None):
    costs = pooled(panels)["cost"]
    ok = service(panels)
    if eligible is not None:
        ok &= eligible
    picks = []
    for factor in BUDGETS:
        accept = np.flatnonzero(ok & (costs <= factor * limit))
        if not len(accept):
            picks.append(-1)
        else:
            picks.append(
                int(accept[np.lexsort((costs[accept], -hits[accept].astype(int)))[0]])
            )
    return picks
