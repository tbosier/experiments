"""Four joint sign/latency hypotheses. Only issued actions and spin enter the filter."""

import numpy as np
from sign import GAIN, NOISE, SIDE, SWAP

CHANGE = 0.002
TRANSITION = np.full((4, 4), CHANGE / 3)
np.fill_diagonal(TRANSITION, 1 - CHANGE)
# A coast has less spin dispersion than a main burn. Include a noise floor.
VAR = np.square([0.0025, 0.007, 0.011, 0.007])


class Belief:
    def __init__(self, n, rule):
        self.flip = np.zeros(n, bool)
        self.air = np.ones(n, bool)
        self.w = None
        self.issued = self.prev = np.zeros(n, np.int8)
        self.prob = np.tile([0.97, 0.01, 0.01, 0.01], (n, 1))
        self.dynamic = rule == "imm"
        if self.dynamic:
            self.bias = np.zeros_like(self.prob)
            self.var = np.full_like(self.prob, 0.009**2)

    def observe(self, change):
        c = self.prob @ TRANSITION
        current, previous = SIDE[self.issued], SIDE[self.prev]
        pred = GAIN * np.stack((current, previous, -current, -previous), axis=-1)
        if self.dynamic:
            # Match first and second moments conditional on the next mode.
            b = ((self.prob * self.bias) @ TRANSITION) / c
            second = ((self.prob * (self.var + self.bias**2)) @ TRANSITION) / c
            p = np.maximum(second - b**2, 0) + 0.0015**2
            r = VAR[np.stack((self.issued, self.prev, self.issued, self.prev), axis=-1)]
            variance = p + r
            pred += b
        else:
            variance = NOISE**2
        innovation = change[:, None] - pred
        # Gaussian with a broad outlier component, evaluated BEFORE learning bias.
        like = np.exp(-0.5 * innovation**2 / variance) / np.sqrt(2 * np.pi * variance)
        gross = 0.002 / 0.24
        mass = c * (0.998 * like + gross)
        self.prob = mass / mass.sum(axis=1, keepdims=True)
        if self.dynamic:
            # Downweight residuals that look like outliers under this mode.
            k = (p / variance) * (0.998 * like / (0.998 * like + gross))
            self.bias = b + k * innovation
            self.var = p * (1 - k)
        rev = self.prob[:, 2:].sum(axis=1)
        sure = (rev >= 0.95) | (rev <= 0.05)
        # A silent or purely alternating pair cannot separate the two signs by itself.
        commit = sure & self.air & (current + previous != 0)
        self.flip = np.where(commit, rev >= 0.95, self.flip)

    def decide(self, obs, requested):
        self.air &= ~obs[:, 6:].any(axis=1)
        if self.w is not None:
            self.observe(obs[:, 5] - self.w)
        self.w = obs[:, 5].copy()
        issued = np.where(self.flip, SWAP[requested], requested)
        self.prev, self.issued = self.issued, issued.astype(np.int8)
        return issued


def diagnostic_filters():
    for rule in ("hmm", "imm"):
        model = Belief(1, rule)
        model.prev[:] = 1
        model.issued = np.array([3])
        for _ in range(10):
            model.observe(-GAIN * SIDE[model.issued])
            model.prev, model.issued = model.issued, model.prev
            assert not model.flip[0]
        for reversed_ in (True, False):
            for _ in range(6):
                model.prev = model.issued = np.array([1])
                model.observe(np.array([-GAIN if reversed_ else GAIN]))
            assert model.flip[0] == reversed_
            np.testing.assert_allclose(model.prob.sum(), 1)
    return "alternating, separation and restoration passed"
