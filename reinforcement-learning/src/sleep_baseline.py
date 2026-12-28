"""Fit short Boolean conjunctions directly to the warehouse observations."""

from itertools import combinations

import numpy as np

_OFFSETS = np.arange(256)


def _clause(positives: set[str], negatives: set[str]) -> np.ndarray:
    """Cover all positives with the fewest literals, breaking ties by sensor index."""
    if not positives:
        return np.zeros(256, dtype=bool)

    # Only literals shared by every positive can occur in a single covering clause.
    shared = [
        (j, column[0])
        for j, column in enumerate(zip(*positives, strict=True))
        if len(set(column)) == 1
    ]
    for length in range(len(shared) + 1):
        for terms in combinations(shared, length):
            if any(all(p[j] == bit for j, bit in terms) for p in negatives):
                continue
            mask = sum(1 << j for j, _ in terms)
            value = sum(int(bit) << j for j, bit in terms)
            return (_OFFSETS & mask) == value

    # When no single conjunction separates the observations, keep exact matches.
    return np.isin(_OFFSETS, [int(p[::-1], 2) for p in positives])


def infer(warehouses: list[dict]) -> np.ndarray:
    """Predict pauses by warehouse and sensor bitmask, with x0 at bit zero.

    Fit routine pauses and widespread incidents separately, allowing overlap.
    A general incident must occur at every visited location, across more than
    one location, with no clear visits. Mixed patterns stay eligible for local
    exceptions downstream. Missing patterns impose no constraints.
    """
    predictions = np.zeros((len(warehouses), 256), dtype=bool)
    for i, log in enumerate(warehouses):
        routine = set(log["ordinary"])
        widespread = set()
        go = set(log["clear_only"])
        for pattern, clears, _, places, affected in log["incidents"]:
            if clears == 0 and affected == places > 1:
                widespread.add(pattern)
            else:
                go.add(pattern)
        predictions[i] = _clause(routine, go) | _clause(widespread, go)
    return predictions


def fit_parities(new, old):
    """Find the shortest subset of sensors whose parity predicts each old bit."""
    new, old = np.asarray(new, dtype=int), np.asarray(old, dtype=int)
    if new.shape != old.shape or new.ndim != 1 or len(new) == 0:
        raise ValueError("Provide paired codes")
    table = np.array([i.bit_count() & 1 for i in range(256)])
    masks = np.array(sorted(range(256), key=int.bit_count))
    preds = table[new[:, None] & masks]
    result = np.zeros(256, dtype=int)
    for bit in range(8):
        match = (preds == ((old[:, None] >> bit) & 1)).all(0)
        if not match.any():
            raise ValueError("No exact subset parity")
        result |= table[_OFFSETS & masks[np.argmax(match)]] << bit
    return result
