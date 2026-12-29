"""Fixed design, indexed by initialization seed, with no accelerators required to read it."""

from itertools import permutations

from courses import TARGETS

SEEDS = tuple(range(701, 707))
GROUP = 3
BLOCK = 16
LESSON_UPDATES = 192
GAME_UPDATES = 160
ACTIONS = 8192
CONDITIONS = ("scratch", "six", "twelve", "eighteen", "full", "repeat")
SEQUENCES = ("increasing", "balanced")
ORDERS = list(permutations(range(1, 4)))
BARS = (0, 6, 12, 18, 24, 6)
THRESHOLD = 0.80


def order(seed):
    return [0, *ORDERS[(seed - SEEDS[0]) % 6]]


def schedule(seed, stage, repeat=False):
    packs = order(seed)[:stage]

    def cycle(sub, n):
        return [6 * sub[(i // 6) % len(sub)] + i % 6 for i in range(n)]

    if repeat or stage == 1:
        return cycle([0], 128)
    return cycle([packs[-1]], 64) + cycle(packs[:-1], 64)


def games(seed, mode):
    i = (seed - SEEDS[0]) % 6
    tiers = (1, 2, 3) if mode == "increasing" else ORDERS[i]
    return [TARGETS[3 * (t - 1) + (x - 1)] for t in tiers for x in ORDERS[i]]


def prep(stage, repeat):
    return "repeat" + str(stage) if repeat and stage > 1 else CONDITIONS[stage]
