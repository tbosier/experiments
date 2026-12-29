"""A first response can resolve the sign, but sometimes neither lag is ruled out."""

import numpy as np
from sign import SIDE, SWAP


def decide(rule, y, current, previous):
    u, v = SIDE[current], SIDE[previous]
    if rule == "repeat":
        valid = (u == v) & (u != 0) & (abs(y) >= 0.012) & (abs(y) <= 0.068)
        return valid, (u * y < 0)
    if rule != "feasible":
        raise ValueError(rule)

    def possible(a, s):
        radius = np.where(a == 0, 0.020, np.where(a == 2, 0.034, 0.028))
        return abs(y - s * 0.04 * SIDE[a]) <= radius

    positive = possible(current, 1) | possible(previous, 1)
    negative = possible(current, -1) | possible(previous, -1)
    return positive ^ negative, negative


class Single:
    def __init__(self, n, rule):
        self.flip = np.zeros(n, bool)
        self.air = np.ones(n, bool)
        self.current = self.previous = np.zeros(n, np.uint8)
        self.rule = rule
        self.w = None

    def decide(self, obs, requested):
        self.air &= ~obs[:, 6:].any(1)
        if self.w is not None:
            valid, negative = decide(
                self.rule, obs[:, 5] - self.w, self.current, self.previous
            )
            self.flip = np.where(self.air & valid, negative, self.flip)
        self.w = obs[:, 5].copy()
        issued = np.where(self.flip, SWAP[requested], requested)
        self.previous, self.current = self.current, issued.astype(np.uint8)
        return issued
