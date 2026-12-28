"""Drift Relay. Vectorized pulse flight through moving radio beacons."""

import torch

LEGS = 12
PER_LEG = 24
HORIZON = PER_LEG * LEGS
RADIUS = 0.20
VALIDATION = 7812394
TEST = 2804791


def courses(count, seed, device):
    """One row contains the complete exogenous randomness of one flight."""
    gen = torch.Generator().manual_seed(seed)
    data = torch.rand((count, 2 + 3 * LEGS), generator=gen) * 2 - 1
    data[:, 0] *= 0.25
    data[:, 1] *= 0.5
    data[:, 2::3] *= 0.46
    return data.to(device)


class Relay:
    def __init__(self, library, lanes, automatic, radius=RADIUS):
        if not 0 < radius < 1:
            raise ValueError("Beacon tolerance must be between zero and one")
        self.radius = radius
        self.library = library
        self.automatic = automatic
        self.lanes = lanes
        self.index = lanes
        self.h = library[lanes, 0]
        self.v = library[lanes, 1]
        self.tick = torch.zeros_like(lanes)
        self.leg = torch.zeros_like(lanes)
        self.active = torch.ones_like(lanes, dtype=torch.bool)
        self.refresh()

    def refresh(self):
        column = 2 + self.leg * 3
        self.y = self.library[self.index, column]
        self.d = self.library[self.index, column + 1]
        self.g = self.library[self.index, column + 2]
        upcoming = self.library[self.index, (column + 3).clamp_max(2 + 3 * (LEGS - 1))]
        self.p = torch.where(self.leg == LEGS - 1, 0.0, upcoming)

    def obs(self):
        remaining = PER_LEG - self.tick
        c = self.y - 0.0075 * remaining * self.d
        return torch.stack(
            (
                self.h,
                self.v,
                c,
                self.d,
                c - self.h,
                remaining / PER_LEG,
                self.g,
                self.p,
            ),
            -1,
        )

    def step(self, pulse):
        v = torch.where(pulse, 1.0, (self.v - (0.26 + 0.04 * self.g)).clamp_min(-1.5))
        h = self.h + 0.05 * v
        check = self.tick + 1 == PER_LEG
        fail = (h.abs() > 1) | (check & ((h - self.y).abs() > self.radius))
        caught = check & ~fail & self.active
        done = fail | (check & (self.leg == LEGS - 1))
        reward = torch.where(fail, -1.0, 0.01 + caught.float())
        if self.automatic:
            self.index = self.index + done * self.lanes.shape[-1]
            self.h = torch.where(done, self.library[self.index, 0], h)
            self.v = torch.where(done, self.library[self.index, 1], v)
            self.tick = torch.where(done | check, 0, self.tick + 1)
            self.leg = torch.where(done, 0, self.leg + caught)
            self.refresh()
        else:
            self.active = self.active & ~done
            self.h, self.v = h, v
            self.tick = (self.tick + 1) % PER_LEG
            self.leg = (self.leg + caught).clamp_max(LEGS - 1)
            # Fixed-duration evaluation keeps all lanes on the same clock.
        return reward, done, caught


def training_world(seeds, arms, lanes, budget, device, radius=RADIUS):
    # Starting within +/-0.25 and moving at most 0.075/tick gives a conservative
    # lower bound of ten ticks per episode. Use a separate stream in each lane.
    per_seed = (2 + budget // lanes // 10) * lanes
    data = torch.cat([courses(per_seed, 310000 + s, device) for s in seeds])
    index = (
        torch.arange(lanes, device=device)
        + torch.arange(len(seeds), device=device)[:, None] * per_seed
    )
    return Relay(data, index.repeat(arms, 1), True, radius)


@torch.no_grad()
def evaluate(policy, count, trials, radius=RADIUS):
    indices = torch.arange(len(trials), device=trials.device).expand(count, -1)
    world = Relay(trials, indices, False, radius)
    score = torch.zeros_like(indices, dtype=torch.int16)
    for step in range(HORIZON):
        if step and step % PER_LEG == 0:
            world.refresh()
        _, _, caught = world.step(policy(world.obs()) > 0)
        score += caught
    return score
