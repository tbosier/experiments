"""Two rooms joined by a locked bridge. Physical state is cell plus possession of a key."""

from dataclasses import dataclass

import numpy as np
import torch

from learner import World, evaluate, greedy_score
from rules import (
    CLAUSES,
    CODES,
    FEATURES,
    FIRST,
    FULL,
    KEY,
    POOLS,
    SECOND,
    SINGLES,
    TRUTH,
    book,
)
from tasks import CELLS, DELTA, DIM, DIRECTION, OPEN, POSITION, SIDE, generate

LEFT = np.flatnonzero(np.arange(CELLS) % SIDE < SIDE // 2)
RIGHT = np.flatnonzero(np.arange(CELLS) % SIDE >= SIDE // 2)
STATES = 2 * CELLS
READERS = ("mixed_reader", "bank_equal", "bank_long", "pair_reader", "oracle")


@dataclass
class Rooms:
    key: int
    goal: int
    edges: np.ndarray
    bridge: int

    @property
    def starts(self):
        return LEFT[LEFT != self.key]

    def inputs(self):
        x = np.zeros((STATES, 4, FEATURES), dtype=np.float32)
        cells = np.arange(STATES) % CELLS
        coords = np.array([divmod(i, SIDE) for i in cells])
        x[..., DIRECTION] = np.eye(4)
        x[..., POSITION] = np.eye(CELLS)[cells, None]
        x[..., DELTA] = ((coords[self.goal] - coords) / (SIDE - 1))[:, None, :]
        x[..., KEY] = np.where(np.arange(STATES)[:, None] >= CELLS, 1, -1)
        x[:CELLS, :, KEY + 1 : KEY + 3] = (
            (coords[self.key] - coords[:CELLS]) / (SIDE - 1)
        )[:, None, :]
        return x


def rooms(seed, stage):
    """Random spanning tree plus five extra passages on each side."""
    rng = np.random.default_rng([seed, stage, 638301])
    key, goal = int(rng.choice(LEFT)), int(rng.choice(RIGHT))
    edges = np.tile(np.arange(CELLS)[:, None], (1, 4))

    def add(i, d, j):
        edges[i, d] = j
        edges[j, (d + 2) % 4] = i

    for half in (LEFT, RIGHT):
        walls = [
            (i, d, i + offset)
            for i in half
            for d, offset in ((1, 1), (2, SIDE))
            if i + offset in half
        ]
        rng.shuffle(walls)
        groups = np.arange(CELLS)
        remaining = []
        for i, d, j in walls:
            if groups[i] == groups[j]:
                remaining.append((i, d, j))
            else:
                groups[groups == groups[i]] = groups[j]
                add(i, d, j)
        for k in rng.choice(len(remaining), 5, replace=False):
            add(*remaining[k])
    before = edges.copy()
    before[before == key] += CELLS
    bridge = int(rng.choice(LEFT[LEFT % SIDE == SIDE // 2 - 1]))
    add(bridge, 1, bridge + 1)
    return Rooms(key, goal + CELLS, np.concatenate([before, edges + CELLS]), bridge)


def statements(board, seed, stage, pool, repeat):
    """Encode each legal move by TT and each illegal move by TF, FT or FF."""
    rng = np.random.default_rng([seed, stage, repeat, 75129])
    shape = board.edges.shape
    open_bit = board.edges != np.arange(STATES)[:, None]
    status = np.where(open_bit, 3, rng.integers(3, size=shape))
    tags = rng.integers(6, size=shape)
    tags = np.stack([tags, (tags + rng.integers(1, 6, size=shape)) % 6])
    outcomes = np.stack([status >= 2, status % 2 == 1])
    group = 2 * tags + outcomes
    ids, size = book(POOLS[pool])
    codes = ids[group, rng.integers(size[group])]
    assert np.array_equal(TRUTH[tags, codes].all(0), open_bit)
    return tags, codes


@torch.no_grad()
def compile_readers(banks, short):
    """Enumerate network outputs without truth labels. Threshold each slot at 0.5."""
    n = len(banks[FULL]["w0"])
    device = banks[FULL]["w0"].device
    tables = []
    for r, mask in enumerate(SINGLES):
        found = []
        for slot in (FIRST, SECOND):
            x = torch.zeros(1, CODES, FEATURES, device=device)
            x[..., slot] = torch.as_tensor(CLAUSES[r], device=device)
            states = (banks[FULL], short[mask], banks[mask])
            found.append(
                torch.stack([evaluate(s, x.expand(n, -1, -1)) > 0.5 for s in states])
            )
        tables.append(torch.stack(found, 2))
    # [method, seed, slot, rule, raw code]
    return torch.stack(tables, 3).cpu().numpy()


class NewPlain(World):
    def __init__(self, seeds, device):
        super().__init__([generate(s + 820_000, 83) for s in seeds], device)

    def groups(self, copies):
        x, edges, goals = super().groups(copies)
        return torch.nn.functional.pad(x, (0, FEATURES - DIM)), edges, goals


class LockedWorld:
    def __init__(
        self, seeds, stage, device, tables, pair_model, methods, repeat=0, cut=64
    ):
        self.device, self.n = device, len(seeds)
        self.boards = [rooms(s, stage) for s in seeds]
        self.methods = methods
        self.edges = torch.as_tensor(
            np.stack([m.edges for m in self.boards]), device=device
        )
        self.goals = torch.tensor([m.goal for m in self.boards], device=device)[:, None]
        self.eval_starts = torch.as_tensor(
            np.stack([m.starts for m in self.boards]), device=device
        )
        with_key = torch.arange(CELLS, STATES, device=device)[None, :].expand(
            self.n, -1
        )
        with_key = with_key[with_key != self.goals].view(self.n, -1)
        # About half of the starts practice the second leg. All scored starts are unkeyed.
        self.train_starts = torch.cat([self.eval_starts, self.eval_starts, with_key], 1)
        self.pickup = (
            (self.edges >= CELLS)
            & (torch.arange(STATES, device=device)[None, :, None] < CELLS)
        ).flatten(1)
        tags, codes = map(
            np.stack,
            zip(
                *[
                    statements(
                        m,
                        s,
                        stage,
                        (
                            "adapt"
                            if repeat == 0
                            else ("discovery" if s < cut else "confirmation")
                        ),
                        repeat,
                    )
                    for s, m in zip(seeds, self.boards, strict=True)
                ],
                strict=True,
            ),
        )
        raw = np.stack([m.inputs() for m in self.boards])
        for j, slot in enumerate((FIRST, SECOND)):
            raw[..., slot] = CLAUSES[tags[:, j], codes[:, j]]
        self.direct = torch.as_tensor(raw, device=device)
        self.physical = self.direct.clone()
        self.physical[..., FIRST] = 0
        self.physical[..., SECOND] = 0
        idx = np.arange(self.n)[:, None, None, None]
        slot = np.arange(2)[None, :, None, None]
        # Table lookup and the pair model consume only statements. The engine's
        # transition table never enters a learned reader.
        pred = tables[:, idx, slot, tags, codes].all(2)
        bits = {
            name: torch.as_tensor(pred[i], device=device)
            for i, name in enumerate(READERS[:3])
        }
        inp = torch.zeros_like(self.direct)
        inp[..., FIRST] = self.direct[..., FIRST]
        inp[..., SECOND] = self.direct[..., SECOND]
        bits["pair_reader"] = (
            evaluate(pair_model, inp.flatten(1, 2)).view(self.n, STATES, 4) > 0.5
        )
        valid = self.edges != torch.arange(STATES, device=device)[None, :, None]
        bits["oracle"] = valid
        self.bits = bits
        self.accuracy = (
            torch.stack([(b == valid).float().mean((1, 2)) for b in bits.values()])
            .cpu()
            .numpy()
        )

    def observations(self, method):
        if method not in self.bits:
            return self.direct
        x = self.physical.clone()
        x[..., OPEN] = torch.where(self.bits[method], 1.0, -1.0)
        return x

    def groups(self, copies):
        assert copies == len(self.methods)
        x = torch.cat([self.observations(method) for method in self.methods]).flatten(
            1, 2
        )
        return x, self.edges.flatten(1).repeat(copies, 1), self.goals.repeat(copies, 1)

    @torch.no_grad()
    def test(self, weights):
        k = len(self.methods)
        x, edges, goals = self.groups(k)
        q = evaluate(weights, x)
        score = greedy_score(q, edges, goals, self.eval_starts.repeat(k, 1))
        actions = q.view(k, self.n, STATES, 4).argmax(3)
        return score.view(k, self.n).cpu().numpy(), actions.cpu().numpy()
