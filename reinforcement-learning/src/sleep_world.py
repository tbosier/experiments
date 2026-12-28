"""Synthetic, offline binary decisions. Never use the toy cost model for real safety decisions."""

from dataclasses import dataclass

import numpy as np

FLAGS = 8
PATTERNS = 1 << FLAGS
DAYS = 6
SITES = 384
NEW = 768
SPECIAL = 12
COST = 20
CAPACITY = 8
NOISE = 0.01
SIGNALS = ((np.arange(PATTERNS)[:, None] >> np.arange(FLAGS)) & 1).astype(np.float32)
INPUTS = 2 * SIGNALS - 1


@dataclass
class Logs:
    # Each location has one fixed visible 8-bit pattern. The policy never sees
    # location identifiers as numeric features. IDs support equality tests only.
    pattern: np.ndarray
    # Aggregated feedback [day, agent, key, outcome]. Outcomes are clear,
    # ordinary pause, and high-cost pause. There are no cause labels here.
    visits: np.ndarray


@dataclass
class Truth:
    ordinary: np.ndarray
    warning: np.ndarray
    local: np.ndarray
    withheld: np.ndarray


def generate(n, seed):
    """Six nights plus one future day. Split locations and signals before logging."""
    total = SITES + (DAYS + 1) * NEW
    pattern = np.empty((n, total), dtype=np.int64)
    ordinary = np.empty((n, PATTERNS), bool)
    warning = np.empty_like(ordinary)
    withheld = np.zeros_like(ordinary)
    local = np.zeros((n, total), bool)
    counts = np.zeros((DAYS + 1, n, total, 3), dtype=np.int16)
    for i in range(n):
        rng = np.random.default_rng([seed, i])
        # Hide the meanings of sensors independently in each world.
        bits = SIGNALS[:, rng.permutation(FLAGS)].astype(bool) ^ rng.integers(
            2, size=FLAGS
        ).astype(bool)
        ordinary[i] = bits[:, 0] & bits[:, 1]
        warning[i] = ~ordinary[i] & bits[:, 2:7].all(1)
        quiet = ~(ordinary[i] | warning[i])
        for cls, number in [(ordinary[i], 16), (warning[i], 1), (quiet, 47)]:
            withheld[i, rng.choice(np.flatnonzero(cls), number, replace=False)] = True
        pattern[i] = rng.choice(np.flatnonzero(~withheld[i]), size=total)
        local[
            i,
            rng.choice(
                np.flatnonzero(quiet[pattern[i, :SITES]]), SPECIAL, replace=False
            ),
        ] = True
        # Recurring locations have different popularity. A new location occurs
        # exactly once. IDs are shuffled so position cannot break ties by type.
        popularity = np.clip(rng.lognormal(1, 0.85, SITES), 0.25, 15)
        for day in range(DAYS + 1):
            keys = np.r_[np.arange(SITES), SITES + day * NEW + np.arange(NEW)]
            size = np.r_[rng.poisson(popularity), np.ones(NEW, dtype=int)]
            usual = ordinary[i, pattern[i, keys]]
            hazard = warning[i, pattern[i, keys]] | local[i, keys]
            surprise = rng.binomial(size, NOISE) * (~usual & ~hazard)
            counts[day, i, keys, 2] = size * hazard + surprise
            counts[day, i, keys, 1] = size * usual
            counts[day, i, keys, 0] = size * (~usual & ~hazard) - surprise
        # A fixed per-agent permutation with no category information.
        perm = rng.permutation(total)
        counts[:, i] = counts[:, i, perm, :]
        pattern[i] = pattern[i, perm]
        local[i] = local[i, perm]
    return Logs(pattern, counts), Truth(ordinary, warning, local, withheld)


def utility(counts):
    """Measured cost of going minus measured cost of pausing."""
    return counts[..., 1] + COST * counts[..., 2] - counts[..., 0]


def group(pattern, stats):
    n = len(pattern)
    index = (pattern + PATTERNS * np.arange(n)[:, None]).ravel()
    values = [
        np.bincount(index, weights=s.ravel(), minlength=n * PATTERNS).reshape(
            n, PATTERNS
        )
        for s in stats
    ]
    return np.stack(values, 2).astype(np.float32)


def summarize(pattern, visits):
    """Features for the two forecasts. Nothing here depends on tomorrow."""
    clear, routine, urgent = visits.astype(np.float32).transpose(2, 0, 1)
    total = clear + routine + urgent
    positive = routine + urgent
    counts = group(
        pattern,
        [
            clear,
            routine,
            urgent,
            total > 0,
            positive > 0,
            urgent > 0,
            utility(visits) > 0,
        ],
    )
    a, b, c, keys, positive_keys, urgent_keys, votes = counts.transpose(2, 0, 1)
    freq = (a + b + c).clip(1)
    distinct = keys.clip(1)
    signal_x = np.stack(
        [
            np.log1p(a),
            np.log1p(b),
            np.log1p(c),
            np.log1p(keys),
            (b + c) / freq,
            c / freq,
            positive_keys / distinct,
            urgent_keys / distinct,
            votes / distinct,
        ],
        2,
    )
    site_x = np.stack(
        [
            np.log1p(clear),
            np.log1p(routine),
            np.log1p(urgent),
            positive / total.clip(1),
            urgent / total.clip(1),
        ],
        2,
    )
    return counts, signal_x, site_x


def development_examples(logs):
    """Only development worlds supply training targets to the memory managers."""
    data = [[], []]
    for day in range(DAYS):
        current, nxt = logs.visits[day : day + 2]
        counts, signals, sites = summarize(logs.pattern, current)
        # Predict value at OTHER sites with the same signal. The future sample
        # excludes the locations observed today. No special-case flags needed.
        seen = current.sum(2) > 0
        future = group(logs.pattern, [utility(nxt) * ~seen, nxt.sum(2) * ~seen])
        keep = (counts[:, :, 3] > 0) & (future[:, :, 1] > 0)
        returns = future[:, :, 0] / future[:, :, 1].clip(1)
        data[0].append((signals[keep], returns[keep]))
        # Predict the total cost difference at this exact ID, including a zero
        # return if it is never seen again. IDs and sensor content stay hidden.
        data[1].append((sites[seen], utility(nxt)[seen].astype(np.float32)))
    return [
        (np.concatenate(x), np.concatenate(y))
        for x, y in (zip(*records, strict=True) for records in data)
    ]
