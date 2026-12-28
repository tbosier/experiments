"""Balanced decision problems over six Boolean predicates and one control."""

from itertools import permutations

import numpy as np
import torch

from tasks import DIM

RULES = ("all", "any", "none", "one", "order", "path")
FULL = (1 << len(RULES)) - 1
SYMBOLS, PAIRS = FULL + 1, FULL + 2
SINGLES = tuple(1 << i for i in range(len(RULES)))
# Preserve the first 96 inputs exactly. Two clauses each have 12 data bits and
# seven possible tags. The last ten inputs are reserved for navigation.
WIDTH = 19
FIRST = slice(DIM, DIM + WIDTH)
SECOND = slice(DIM + WIDTH, DIM + 2 * WIDTH)
FEATURES = 144
KEY = DIM + 2 * WIDTH
CODES = 4096
# 0 is the source, 1..3 are intermediate nodes, 4 is the destination.
LINKS = (
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (1, 3),
    (2, 1),
    (2, 3),
    (3, 1),
    (3, 2),
    (1, 4),
    (2, 4),
    (3, 4),
)


def label(mask):
    if mask in (0, SYMBOLS, PAIRS):
        return {0: "prior", SYMBOLS: "symbols", PAIRS: "pair practice"}[mask]
    return "+".join(rule for i, rule in enumerate(RULES) if mask & (1 << i))


def make_data():
    values = np.arange(CODES)
    bits = ((values[:, None] >> np.arange(12)) & 1).astype(bool)
    held, required = values & 63, values >> 6
    shared = held & required
    reached = np.zeros((CODES, 5), dtype=bool)
    reached[:, 0] = True
    for _ in range(4):
        for col, (u, v) in enumerate(LINKS):
            reached[:, v] |= reached[:, u] & bits[:, col]
    control = np.random.default_rng(6721).permutation(64)[held] < 32
    truth = np.stack(
        (
            shared == required,
            shared != 0,
            shared == 0,
            (shared != 0) & ((shared & (shared - 1)) == 0),
            held >= required,
            reached[:, 4],
            control,
        )
    )
    features = np.zeros((7, CODES, WIDTH), dtype=np.float32)
    features[:, :, :12] = bits.astype(np.float32) - 0.5
    features[:, :, 12:] = np.eye(7, dtype=np.float32)[:, None, :] * 1.5
    # No raw 12-bit input appears on both sides of a split, even under a new tag.
    order = np.random.default_rng(220981).permutation(CODES)
    pools = dict(
        zip(
            ("practice", "adapt", "discovery", "confirmation"),
            np.split(order, [2048, 3072, 3584]),
            strict=True,
        )
    )
    return features, truth, pools


CLAUSES, TRUTH, POOLS = make_data()


def book(pool):
    # Sample by rank within each truth class. Oversampling a rare class is
    # intentional so no class prior can identify the correct option.
    choices = []
    counts = []
    for row in TRUTH:
        for value in (False, True):
            ids = pool[row[pool] == value]
            counts.append(len(ids))
            choices.append(np.pad(ids, (0, len(pool) - len(ids))))
    return np.stack(choices), np.array(counts)


def schedule():
    # 60 is a multiple of 1..6. All families in a subset are sampled uniformly.
    rows = []
    for mask in range(PAIRS + 1):
        ids = [i for i, b in enumerate(SINGLES) if mask & b]
        if mask == SYMBOLS:
            ids = [6]
        if mask in (0, PAIRS):
            ids = list(range(6))
        rows.append(np.resize(ids, 60))
    return np.stack(rows)


class Menus:
    """One generator per split. Random ranks are shared across paired policies."""

    def __init__(self, split, seeds, device, rng):
        self.n = seeds
        self.device = device
        self.rng = torch.Generator(device=device).manual_seed(rng)
        table, sizes = book(POOLS[split])
        self.ids = torch.as_tensor(table, device=device)
        self.sizes = torch.as_tensor(sizes, device=device)
        self.features = torch.as_tensor(CLAUSES, device=device)
        self.perms = torch.tensor(list(permutations(range(4))), device=device)
        self.pick = torch.as_tensor(schedule(), device=device)

    def rand(self, high, batch, *tail):
        return torch.randint(
            high, (self.n, batch, *tail), device=self.device, generator=self.rng
        )

    def clauses(self, tag, answer, rank):
        # Shapes [arm, seed, menu], [seed, menu, choice], [seed, menu, choice].
        index = tag[..., None] * 2 + answer
        code = self.ids[index, (rank * self.sizes[index]) >> 24]
        return self.features[tag[..., None], code]

    def draw(self, masks, batch, fixed=None, ordered=None):
        """Return features, winning option and primary tag. Pair tasks require both
        clauses. Each pair menu contains TT, TF, FT and FF in a random order.
        """
        masks = masks[:, None, None]
        tags = self.pick[masks, self.rand(60, batch)]
        if ordered is not None:
            tags[: len(ordered)] = ordered
        if fixed is not None:
            tags.fill_(fixed)
        ordering = self.perms[self.rand(24, batch)]
        winner = (ordering == 3).long().argmax(-1)
        single = masks != PAIRS
        left = torch.where(single[..., None], ordering == 3, ordering >= 2)
        a = self.clauses(tags, left, self.rand(1 << 24, batch, 4))
        which = self.rand(2, batch).bool()[..., None, None]
        shape = (len(masks), self.n, batch, 4, FEATURES)
        x = torch.zeros(shape, device=self.device)
        x[..., FIRST] = a * (~single[..., None, None] | which)
        x[..., SECOND] = a * (single[..., None, None] & ~which)
        # The sole pair curriculum is always the final row when present.
        if fixed is None:
            other = (tags[-1:] + 1 + self.rand(5, batch)) % len(RULES)
            b = self.clauses(other, ordering % 2 == 1, self.rand(1 << 24, batch, 4))
            x[-1:, ..., SECOND] = torch.where(
                single[-1:, ..., None, None], x[-1:, ..., SECOND], b
            )
        return x.flatten(0, 1).flatten(1, 2), winner, tags
