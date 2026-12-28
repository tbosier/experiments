"""Preserve greedy choices by storing just the ordering within each Boolean class."""

import itertools
import json
from functools import lru_cache

import numpy as np

from skill import values
from sleep_compiler import run_graph
from sleep_propose import ORDER


def compiled_labels(graph):
    # Reader states 00,01,10,11 use 2*a+b. The compiler uses a+2*b.
    order = np.array([0, 2, 1, 3])
    return np.stack([run_graph(graph, f"f{i}", order) for i in np.argsort(ORDER)])


@lru_cache
def rankings(n):
    """Every ranking of n items including ties, with no gaps in the ranks."""
    if n < 1 or n > 4:
        raise ValueError("Only 1..4 Boolean input states per class")
    return [
        v
        for v in itertools.product(range(n), repeat=n)
        if set(v) == set(range(max(v) + 1))
    ]


def groups(labels):
    if labels.shape != (4, 4) or labels.dtype != np.bool_:
        raise ValueError("Expected four Boolean operations on four input pairs")
    for i, row in enumerate(labels):
        for value in (False, True):
            members = np.flatnonzero(row == value)
            if len(members) > 1:
                yield i, members, rankings(len(members))


def code_size(labels):
    size = 1
    for _, _, options in groups(labels):
        size *= len(options)
    return ((size - 1).bit_length() + 7) // 8


def pack(labels, scores):
    # A total order across the Boolean boundary is implicit in the rule.
    if scores.shape != labels.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid empirical rewards")
    for row, y in zip(scores, labels, strict=True):
        if row[y].min(initial=np.inf) <= row[~y].max(initial=-np.inf):
            raise ValueError("The proposed Boolean split would change a choice")
    code = 0
    for i, indices, options in groups(labels):
        rank = np.unique(scores[i, indices], return_inverse=True)[1]
        code = code * len(options) + options.index(tuple(rank))
    return code.to_bytes(code_size(labels), "little")


def unpack(labels, blob):
    if len(blob) != code_size(labels):
        raise ValueError("Invalid preference length")
    code = int.from_bytes(blob, "little")
    scores = labels.astype(np.int8) * 4
    for i, indices, options in reversed(list(groups(labels))):
        code, digit = divmod(code, len(options))
        scores[i, indices] += options[digit]
    if code:
        raise ValueError("Invalid preference code")
    return scores


def preserve(out, prior):
    graph = json.loads((out / "library.graph.json").read_text())
    labels = compiled_labels(graph)
    with np.load(prior / "composition/memory.npz") as z:
        counts = z["counts"][0]
    if (counts[..., 1] == 0).any():
        raise ValueError("No empirical score for at least one input pair")
    scores = values(counts)
    packets = [pack(labels, q) for q in scores]
    path = out / "preferences.bin"
    path.write_bytes(b"".join(packets))
    data = path.read_bytes()
    n = code_size(labels)
    restored = np.stack(
        [unpack(labels, data[i : i + n]) for i in range(0, len(data), n)]
    )
    # A proof for all menus, even with duplicate options and ties.
    options = np.array(list(itertools.product(range(4), repeat=4)))
    before = scores[:, :, options].argmax(3)
    after = restored[:, :, options].argmax(3)
    np.testing.assert_array_equal(before, after)
    return restored, {
        "bytes_per_agent": n,
        "source_bytes_per_agent": counts[0].nbytes,
        "menus_checked": before.size,
        "agents": len(scores),
    }
