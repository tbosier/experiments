"""Estimate wiring using only completed motions. No simulator dependencies."""

import numpy as np

# Mode order is normal now, normal late, reversed now, reversed late.
GAIN, NOISE = 0.04, 0.014
SIDE = np.array([0, 1, 0, -1], np.int8)
SWAP = np.array([0, 3, 2, 1])


def losses(spin_change, sent, previous):
    u = np.stack((sent, previous, -sent, -previous), axis=-1)
    return np.minimum(((spin_change[..., None] - GAIN * u) / NOISE) ** 2, 16)


def agreement(score):
    """Gaussian relative weights with capped residuals. They are not calibrated."""
    mass = np.exp(-0.5 * (score - score.min(axis=-1, keepdims=True)))
    return mass[..., 2:].sum(axis=-1) / mass.sum(axis=-1)


class Wiring:
    def __init__(self, n, rule):
        self.rule = rule
        self.flip = np.zeros(n, bool)
        self.air = np.ones(n, bool)
        self.sent = np.zeros(n, np.int8)
        self.prev = self.sent.copy()
        self.w = None
        if rule == "three":
            self.streak = np.zeros(n, np.int8)
        elif rule in ("best", "vote"):
            self.recent = np.zeros((8, n, 4), np.float32)
            self.index = 0
        else:
            raise ValueError(rule)

    def decide(self, obs, requested):
        self.air &= ~obs[:, 6:].any(axis=1)
        if self.w is not None:
            dw = obs[:, 5] - self.w
            if self.rule == "three":
                # Ignore coasts, main burns and small spin changes.
                vote = np.sign(dw).astype(np.int8) * self.sent
                valid = (np.abs(dw) > 0.012) & (vote != 0)
                updated = np.where(self.streak * vote > 0, self.streak + vote, vote)
                self.streak = np.where(valid, np.clip(updated, -3, 3), self.streak)
                sure = np.abs(self.streak) == 3
                reversed_ = self.streak < 0
            else:
                self.recent[self.index] = losses(dw, self.sent, self.prev)
                self.index = (self.index + 1) % 8
                score = self.recent.sum(axis=0)
                if self.rule == "best":
                    gap = score[:, :2].min(axis=1) - score[:, 2:].min(axis=1)
                    sure = np.abs(gap) > 1e-5
                    reversed_ = gap > 0
                else:
                    p = agreement(score)
                    sure = (p >= 0.95) | (p <= 0.05)
                    reversed_ = p >= 0.95
            self.flip = np.where(sure & self.air, reversed_, self.flip)
        self.w = obs[:, 5].copy()
        issued = np.where(self.flip, SWAP[requested], requested)
        self.prev, self.sent = self.sent, SIDE[issued]
        return issued


def diagnostic():
    # A primed queue carrying the opposite jet. The two explanations assign
    # exactly equal loss at each alternating tick, even in the presence of noise.
    for sign in (-1, 1):
        u = np.array([1, -1] * 4 + [0, 0, 1, 1])
        prev = np.r_[-1, u[:-1]]
        err = losses(GAIN * sign * u, u, prev)
        assert np.allclose(agreement(err.cumsum(0)[:8]), 0.5)
        assert abs(agreement(err[-8:].sum(0)) - int(sign < 0)) < 0.001
        # Noise-only coasts supply no evidence. Also exercise the stateful rule.
        for rule in ("best", "vote"):
            model = Wiring(1, rule)
            model.sent[:] = -1
            obs = np.zeros((1, 8), np.float32)
            for side in u[:8]:
                model.decide(obs, np.array([1 if side == 1 else 3]))
                obs[:, 5] += sign * GAIN * side
            model.decide(obs, np.array([0]))
            assert not model.flip.any()
    z = np.zeros(16)
    assert agreement(losses(np.arange(16), z, z).sum(0)) == 0.5
    return "silent, alternating and separating histories passed"


if __name__ == "__main__":
    print(diagnostic())
