"""Ferry towns. A finite observation table and a procedural adventure simulator."""

import itertools
from dataclasses import dataclass

import numpy as np
import torch

# A trip has up to ten decisions. Inapplicable scenes take no actions or time.
PROBE, PACK, WALK, LOGIC, MARKET, CACHE, SWITCH, FERRY = range(8)
NAMES = ("walk", "pack", "permit", "market", "cache", "circuit")
PANELS = ("pack", "permit", "market", "cache", "circuit")
TOWNS = tuple(itertools.combinations(range(5), 3))
N = len(TOWNS)
ALL = tuple(range(5))
MOVE = ((0, 1), (1, 0), (0, -1), (-1, 0))
DIM = 48
DISTANCE = 3
LAST = 6


def maps():
    """Hold out complete ordered start and goal pairs, including every orientation."""
    pairs = [[], [], [], []]
    rng = np.random.default_rng(8366)
    for d, side in [(DISTANCE, 5), (LAST, 7)]:
        cells = list(itertools.product(range(side), repeat=2))
        for dx, dy in itertools.product(range(-d, d + 1), repeat=2):
            if abs(dx) + abs(dy) != d:
                continue
            routes = [
                (x, y, x + dx, y + dy) for x, y in cells if (x + dx, y + dy) in cells
            ]
            rng.shuffle(routes)
            if d == LAST:
                pairs[3].extend(routes)
            else:
                pairs[0].extend(routes[4:])
                pairs[1].extend(routes[:2])
                pairs[2].extend(routes[2:4])
    return tuple(np.array(z, dtype=np.int64) for z in pairs)


@dataclass
class Trip:
    scene: torch.Tensor  # [agents,episodes,station], observation index per station
    expected: torch.Tensor
    active: torch.Tensor
    route: torch.Tensor
    wiring: torch.Tensor
    desired: torch.Tensor
    distance: int

    def actions(self):
        a = self.active.sum(-1) + (self.distance - 1) * self.active[:, :, WALK].long()
        return a.sum(1)


class World:
    def __init__(self, device):
        self.device = device
        self.routes = tuple(torch.tensor(z, device=device) for z in maps())
        self.moves = torch.tensor(MOVE, device=device)
        # The actor sees only this table, indexed by the observation it has reached.
        # The exact task identity appears only at the last (local) ferry decision.
        self.start = []
        rows = []
        kinds = []

        def station(k, values):
            self.start.append(len(rows))
            for features in values:
                x = np.zeros(DIM, dtype=np.float32)
                x[k] = 1
                for j, value in features.items():
                    x[j] = value
                rows.append(x)
                kinds.append(k)

        bits = (-1, 1)
        station(PROBE, [{}])
        station(PACK, [{8: b} for b in bits])
        station(
            WALK,
            [
                {9: x / 3, 10: y / 3}
                for x, y in itertools.product(range(-6, 7), repeat=2)
            ],
        )
        station(
            LOGIC,
            [{11: a, 12: b, 13: op} for op, a, b in itertools.product(bits, repeat=3)],
        )
        # Price, toll, wallet. Balance is deliberately not a feature.
        station(
            MARKET,
            [
                {14: (p - 3) / 2, 15: (t - 3) / 2, 16: (w - 6) / 5}
                for p, t, w in itertools.product(range(1, 6), range(1, 6), range(1, 12))
            ],
        )
        # A short history buffer supplies both departure signs. The question arrives later.
        station(
            CACHE,
            [{17: a, 18: b, 19: q} for a, b, q in itertools.product(bits, repeat=3)],
        )
        station(
            SWITCH,
            [
                {20: a, 21: response, 22: goal}
                for a, response, goal in itertools.product(bits, repeat=3)
            ],
        )
        station(FERRY, [{23 + i: 1} for i in range(2 * N)])
        self.x = torch.tensor(np.stack(rows), device=device)
        self.kinds = torch.tensor(kinds, device=device)
        self.mask = torch.zeros(len(rows), 4, device=device)
        self.mask[self.kinds != WALK, 2:] = -1e9

        # A row specifies which decisions a lesson or quest actually requires.
        def required(panels, walk, pier):
            pack, logic, market, cache, switch = (i in panels for i in ALL)
            return [switch, pack, walk, logic, market, cache, switch, pier]

        self.available = torch.tensor(
            [required(t, True, True) for t in TOWNS]
            + [required((), True, False)]
            + [required((p,), False, False) for p in ALL]
            + [required(ALL, True, False)],
            dtype=torch.bool,
            device=device,
        )

    def generator(self, seed):
        return torch.Generator(device=self.device).manual_seed(seed)

    def draw(self, tasks, rules, batch, gen, split=0):
        """tasks [agents] or [agents,batch]. Split 3 is reserved for the long route."""
        n = len(tasks)
        dev = self.device

        def draw(k):
            return torch.randint(k, (n, batch), generator=gen, device=dev)

        if tasks.ndim == 1:
            tasks = tasks[:, None].expand(-1, batch)
        a = self.available[tasks]
        routes = self.routes[split]
        route = routes[draw(len(routes))]
        # 0/1 are the two responses at a sign or stall. The travel action has four directions.
        obs = torch.zeros(n, batch, 8, dtype=torch.long, device=dev)
        label = torch.zeros_like(obs)
        locked = draw(2)
        obs[:, :, PACK] = self.start[PACK] + locked
        label[:, :, PACK] = locked
        left, right, op = draw(2), draw(2), draw(2)
        obs[:, :, LOGIC] = self.start[LOGIC] + 4 * op + 2 * left + right
        label[:, :, LOGIC] = torch.where(op.bool(), (1 - left) | right, left & right)
        price, toll = draw(5) + 1, draw(5) + 1
        # A small random surplus or deficit makes boundary cases common.
        wallet = (price + toll + draw(6) - 3).clamp(1, 11)
        obs[:, :, MARKET] = (
            self.start[MARKET] + ((price - 1) * 5 + toll - 1) * 11 + wallet - 1
        )
        label[:, :, MARKET] = (wallet >= price + toll).long()
        sign0, sign1, q = draw(2), draw(2), draw(2)
        obs[:, :, CACHE] = self.start[CACHE] + sign0 * 4 + sign1 * 2 + q
        label[:, :, CACHE] = torch.where(q.bool(), sign1, sign0)
        wiring, desired = draw(2), draw(2)
        label[:, :, SWITCH] = desired ^ wiring
        # Both tide states occur equally often. The local rule is hidden from the agent.
        tide = (torch.arange(batch, device=dev)[None, :] + draw(2)[:, :1]) % 2
        station = tasks.clamp_max(N - 1) * 2 + tide
        obs[:, :, FERRY] = self.start[FERRY] + station
        label[:, :, FERRY] = rules.gather(1, station)
        return Trip(
            obs,
            label,
            a,
            route,
            wiring,
            desired,
            LAST if split == 3 else DISTANCE,
        )


def simulate(world, trip, policy, coins=None, record=False):
    """A policy is a table of greedy actions, or three CDF cutoffs for sampling."""
    n, _b = trip.wiring.shape
    rows = torch.arange(n, device=world.device)[:, None]
    log = []
    outcomes = []

    def choose(index):
        if coins is None:
            return policy[rows, index]
        cutoffs = policy[rows, index]
        u = coins[len(log), :, :, None]
        return (u >= cutoffs).sum(-1)

    def save(idx, k, action, reward):
        mask = trip.active[:, :, k]
        if record:
            log.append((idx, action, reward * mask, mask))

    def judge(k, index, choice):
        good = choice == trip.expected[:, :, k]
        outcomes.append(good | ~trip.active[:, :, k])
        save(index, k, choice, good.float())

    s = trip.scene
    probe = choose(s[:, :, PROBE])
    response = probe ^ trip.wiring
    save(s[:, :, PROBE], PROBE, probe, torch.zeros_like(probe, dtype=torch.float32))
    # Gold is immediately tempting. A key pays off only at the locked gate.
    cargo = choose(s[:, :, PACK])
    save(s[:, :, PACK], PACK, cargo, (cargo == 0).float() * 0.15)
    carry = cargo == trip.expected[:, :, PACK]
    outcomes.append(carry | ~trip.active[:, :, PACK])
    pos = trip.route[:, :, :2]
    goal = trip.route[:, :, 2:]
    for i in range(trip.distance):
        delta = goal - pos
        idx = world.start[WALK] + (delta[:, :, 0] + 6) * 13 + delta[:, :, 1] + 6
        act = choose(idx)
        pos = (pos + world.moves[act]).clamp(0, 6 if trip.distance == LAST else 4)
        new_dist = (goal - pos).abs().sum(2)
        reward = (delta.abs().sum(2) - new_dist).float() * 0.25
        if i == trip.distance - 1:
            here = new_dist == 0
            outcomes.append(here | ~trip.active[:, :, WALK])
            reward = reward + 0.25 * here.float()
        save(idx, WALK, act, reward)
    if record:
        # Credit arrives after travel. In the isolated packing lesson it arrives at
        # the end of its only action, with no other active choices in between.
        at_end = carry.float() * trip.active[:, :, PACK]
        oi, oa, orr, om = log[-1]
        log[-1] = (oi, oa, orr + at_end * om, om)
        oi, oa, orr, om = log[1]
        log[1] = (oi, oa, orr + at_end * (~trip.active[:, :, WALK]), om)
    for k in (LOGIC, MARKET, CACHE):
        idx = s[:, :, k]
        judge(k, idx, choose(idx))
    idx = world.start[SWITCH] + probe * 4 + response * 2 + trip.desired
    judge(SWITCH, idx, choose(idx))
    idx = s[:, :, FERRY]
    judge(FERRY, idx, choose(idx))
    # Failed rooms do not truncate later opportunities for practice.
    passed = torch.stack(outcomes, -1)
    if record:
        return tuple(torch.stack(z, 1) for z in zip(*log, strict=True))
    return passed.all(-1).float().mean(1), passed.float().mean(1)
