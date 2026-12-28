"""Finite propositional bandit and two views of the same navigation problem."""

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

SIDE = 8
CELLS = SIDE * SIDE
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))
NAMES = "NESW"
# Observation for one candidate. Unused channels are zero in each task.
FORMULA = slice(0, 8)  # P, Q, negate P, negate Q, operator one-hot
GLYPH = slice(8, 16)
OPEN = 16
DIRECTION = slice(17, 21)
DELTA = slice(21, 23)
POSITION = slice(23, 23 + CELLS)
DIM = 96  # aligned for batched GPU multiplies
OPERATORS = ("and", "or", "xor", "implies")


def formula_table():
    """All 64 combinations of two facts, two negation flags and one operator."""
    code = np.arange(64)
    bits = (code[:, None] >> np.arange(4)) & 1
    a, b = (bits[:, :2] ^ bits[:, 2:]).T.astype(bool)
    op = code >> 4
    values = np.stack((a & b, a | b, a ^ b, ~a | b), axis=1)
    features = np.column_stack((2 * bits - 1, np.eye(4)[op])).astype(np.float32)
    return features, values[code, op]


FORMULAS, TRUTH = formula_table()
# Arbitrary fixed mapping from distinct 8-bit symbols to reward classes.
_glyph_ids = np.random.default_rng(726).choice(256, 64, replace=False)
GLYPHS = (2 * ((_glyph_ids[:, None] >> np.arange(8)) & 1) - 1).astype(np.float32)
MARKED = np.arange(64) >= 32


def codebook(values, allowed=None):
    """Use a common multiple to sample uniformly within either truth class."""
    mask = True if allowed is None else allowed
    classes = [np.flatnonzero((values == x) & mask) for x in (False, True)]
    if not all(len(ids) for ids in classes):
        raise ValueError("Menus require both truth values")
    n = math.lcm(*map(len, classes))
    return np.stack([np.resize(ids, n) for ids in classes])


@dataclass
class Maze:
    goal: int
    edges: np.ndarray  # [cell, move], a wall is a self-loop
    codes: np.ndarray  # [cell, move], formula ID

    def distances(self):
        dist = np.full(CELLS, -1, dtype=int)
        dist[self.goal] = 0
        queue = deque([self.goal])
        while queue:
            u = queue.popleft()
            for v in self.edges[u]:
                if dist[v] == -1:
                    dist[v] = dist[u] + 1
                    queue.append(v)
        return dist

    def features(self, view):
        x = np.zeros((CELLS, 4, DIM), dtype=np.float32)
        if view == "plain":
            x[:, :, OPEN] = 2 * (self.edges != np.arange(CELLS)[:, None]) - 1
        elif view == "gates":
            x[:, :, FORMULA] = FORMULAS[self.codes]
        else:
            raise ValueError(view)
        x[:, :, DIRECTION] = np.eye(4)
        coords = np.array([divmod(i, SIDE) for i in range(CELLS)])
        x[:, :, DELTA] = ((coords[self.goal] - coords) / (SIDE - 1))[:, None, :]
        x[:, :, POSITION] = np.eye(CELLS)[:, None, :]
        return x

    def recode(self, seed):
        rng = np.random.default_rng(seed)
        opened = (self.edges != np.arange(CELLS)[:, None]).astype(int)
        book = codebook(TRUTH)
        codes = book[opened, rng.integers(book.shape[1], size=opened.shape)]
        return Maze(self.goal, self.edges, codes)


def generate(seed, stage):
    """Kruskal spanning tree plus 12 loops. Only the goal is shared by A and B."""
    goal = int(np.random.default_rng([seed, 315]).integers(CELLS))
    rng = np.random.default_rng([seed, stage, 187])
    walls = []
    for u in range(CELLS):
        row, col = divmod(u, SIDE)
        if col < SIDE - 1:
            walls.append((u, 1, u + 1))
        if row < SIDE - 1:
            walls.append((u, 2, u + SIDE))
    rng.shuffle(walls)
    parent = list(range(CELLS))
    edges = np.tile(np.arange(CELLS)[:, None], (1, 4))

    def root(node):
        while parent[node] != node:
            node = parent[node]
        return node

    def connect(u, direction, v):
        edges[u, direction] = v
        edges[v, (direction + 2) % 4] = u

    remaining = []
    for u, direction, v in walls:
        a, b = root(u), root(v)
        if a != b:
            parent[a] = b
            connect(u, direction, v)
        else:
            remaining.append((u, direction, v))
    for i in rng.choice(len(remaining), 12, replace=False):
        connect(*remaining[i])
    return Maze(goal, edges, None).recode([seed, stage, 431])


def move_goal(maze, seed):
    goal = int(np.random.default_rng([seed, 712]).integers(CELLS - 1))
    return Maze(goal + int(goal >= maze.goal), maze.edges, maze.codes)


def pack_actions(actions):
    """Four 2-bit actions per byte, cell 0 in the low bits."""
    a = np.asarray(actions, dtype=np.uint8).reshape(-1, 4)
    return np.bitwise_or.reduce(
        a << np.arange(0, 8, 2, dtype=np.uint8), axis=1
    ).tobytes()


def unpack_actions(data):
    values = np.frombuffer(data, dtype=np.uint8)
    return ((values[:, None] >> np.arange(0, 8, 2)) & 3).reshape(-1)


def rollout(maze, actions, start):
    """Return path and whether greedy play reached the goal before a loop."""
    path = [start]
    seen = set()
    while path[-1] != maze.goal and path[-1] not in seen:
        u = path[-1]
        seen.add(u)
        path.append(int(maze.edges[u, actions[u]]))
    return path, path[-1] == maze.goal
