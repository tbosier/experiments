"""Custom sparse-reward grid games on XLand-MiniGrid tiles, actions and observations."""

from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import world as w
from courses import N_LESSONS, OBJECTIVES, ROWS
from world import AgentState, Board, Colors, R, T, Tiles
from xminigrid.core.actions import take_action
from xminigrid.core.constants import DIRECTIONS
from xminigrid.core.grid import room, two_rooms

observe = w.observe
LIMIT = 160
NTRAIN = 4096
NVAL = 96
NTEST = 256
NOLD = 64
GATES = ("room", "bend", "arch", "closed", "locked", "block", "jammed")
POCKETS = ("empty", "box", "junk", "key")
INFO = j.array(
    [[GATES.index(g), OBJECTIVES.index(o), POCKETS.index(h)] for _, g, o, h in ROWS],
    j.int32,
)
FLOOR = T[Tiles.FLOOR, Colors.BLACK]
JUNK = T[Tiles.PYRAMID, Colors.PURPLE]
BOX = T[Tiles.SQUARE, Colors.YELLOW]
STAR = T[Tiles.STAR, Colors.RED]
BIN = T[Tiles.HEX, Colors.BLUE]
BALL = T[Tiles.BALL, Colors.GREEN]
GOAL = T[Tiles.GOAL, Colors.GREEN]


def generate(task, k):
    gate, objective, pocket = INFO[task]
    random = R.split(k, 5)
    y = R.randint(random[0], (), 1, 5)
    color = R.randint(random[1], (), 1, 7)
    one = j.pad(room(6, 6), ((0, 0), (0, 5), (0, 0)))
    two = two_rooms(6, 11)
    grid = j.where(gate < 2, one, two)
    arch = j.stack(
        [
            FLOOR,
            FLOOR,
            FLOOR,
            T[Tiles.DOOR_CLOSED, color],
            T[Tiles.DOOR_LOCKED, color],
            JUNK,
            T[Tiles.DOOR_CLOSED, color],
        ]
    )[gate]
    grid = grid.at[y, 5].set(j.where(gate >= 2, arch, grid[y, 5]))
    grid = grid.at[y, 4].set(j.where(gate == 6, JUNK, FLOOR))
    # The two internal pillars leave paths around both ends.
    grid = grid.at[2:4, 2].set(j.where(gate == 1, T[Tiles.WALL, Colors.GREY], FLOOR))
    xcoords = j.arange(11)

    def positions(allowed, key):
        weights = j.where(
            (grid[:, :, 0] == Tiles.FLOOR) & allowed, R.uniform(key, (6, 11)), -1.0
        )
        choices = jax.lax.top_k(weights.ravel(), 4)[1]
        return j.stack([choices // 11, choices % 11], -1)

    left = positions(xcoords < 5, random[2])
    right = positions(j.where(gate >= 2, xcoords > 5, xcoords < 5), random[3])
    # Keep all objects distinct from the start and each other.
    target = j.where(gate >= 2, right[0], left[1])
    second = left[2]
    key = T[Tiles.KEY, color]
    grid = grid.at[left[1, 0], left[1, 1]].set(
        j.where((gate == 4) & (pocket != 3), key, FLOOR)
    )
    end = j.stack([GOAL, BALL, FLOOR, STAR, BIN, FLOOR, STAR, BALL])[objective]
    grid = grid.at[target[0], target[1]].set(end)
    extra = j.where(objective == 6, STAR, j.where(objective == 7, JUNK, FLOOR))
    grid = grid.at[second[0], second[1]].set(extra)
    cargo = j.where(gate >= 2, right[1], left[3])
    grid = grid.at[cargo[0], cargo[1]].set(
        j.where((objective == 4) & (pocket != 1), BOX, FLOOR)
    )
    held = j.stack([T[Tiles.EMPTY, Colors.EMPTY], BOX, JUNK, key])[pocket]
    agent = AgentState(
        position=left[0], direction=R.randint(random[4], (), 0, 4), pocket=held
    )
    return Board(grid, agent, j.stack([objective, gate]), task, j.int32(0))


def step_one(b, a):
    pos = b.agent.position + DIRECTIONS[b.agent.direction]
    y, x = pos[0], pos[1]
    face = b.grid[y, x, 0]
    held = b.agent.pocket[0]
    grid, agent, _ = take_action(b.grid, b.agent, a)
    # Fixed consoles cannot be picked up. Toggle a star to extinguish it.
    fixed = (face == Tiles.STAR) | (face == Tiles.HEX)
    refused = fixed & (a == 3)
    grid = j.where(refused, b.grid, grid)
    agent = w.where(refused, b.agent, agent)
    pressed = (face == Tiles.STAR) & (a == 5)
    grid = grid.at[y, x].set(j.where(pressed, FLOOR, grid[y, x]))
    switched = pressed & ~j.any(grid[:, :, 0] == Tiles.STAR)
    deposit = (face == Tiles.HEX) & (held == Tiles.SQUARE) & (a == 4)
    opened = (a == 5) & (grid[y, x, 0] == Tiles.DOOR_OPEN)
    got = (a == 3) & (agent.pocket[0] == Tiles.BALL)
    cleared = (a == 3) & (agent.pocket[0] == Tiles.PYRAMID)
    walk = (a == 0) & (face == Tiles.GOAL)
    success = j.stack([walk, got, opened, switched, deposit, cleared, switched, got])[
        b.goal[0]
    ]
    age = b.age + 1
    done = success | (age == LIMIT)
    r = j.where(success, 1.0 - 0.9 * age / LIMIT, 0.0)
    return b._replace(grid=grid, agent=agent, age=age), r, done, opened


step = jax.vmap(step_one)


def sample(bank, tasks, u):
    return w.subset(bank, NTRAIN * tasks + (u * NTRAIN).astype(j.int32))


def identity(data):
    # Ignore cosmetic color, include facing direction and the held tile.
    return np.concatenate(
        [
            data["grid"][..., 0].reshape(len(data["age"]), -1),
            data["pos"],
            data["direction"][:, None],
            data["pocket"][:, :1],
        ],
        1,
    ).astype(np.uint8)


def unique(data):
    a = np.ascontiguousarray(identity(data))
    return np.sort(
        np.unique(a.view((np.void, a.shape[1])).ravel(), return_index=True)[1]
    )


def maps(folder):
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "maps.npz"
    if path.exists():
        assert w.read(folder / "maps.json")["sha"] == w.digest(path)
        return
    create = jax.jit(jax.vmap(generate, in_axes=(None, 0)))
    entries = []
    sizes = []
    for i, (name, *_) in enumerate(ROWS):
        ks = R.split(R.PRNGKey(197600 + i), 12288)
        d = jax.device_get(w.to_dict(create(j.int32(i), ks)))
        ids = unique(d)
        tiles = d["grid"][..., 0]
        if i == 16:
            # One-room cargo exchange needs a free cell for the first drop.
            adj = d["pos"][:, None, :] + np.asarray(DIRECTIONS)
            free = (
                tiles[np.arange(len(tiles))[:, None], adj[:, :, 0], adj[:, :, 1]]
                == Tiles.FLOOR
            ).any(1)
            ids = ids[free[ids]]
        if i == 32:
            # A fixed bin in the doorway would make the cargo behind it inaccessible.
            blocked = (
                (tiles[:, :, 5] == Tiles.DOOR_LOCKED) & (tiles[:, :, 6] == Tiles.HEX)
            ).any(1)
            ids = ids[~blocked[ids]]
        held = NOLD if i < N_LESSONS else NVAL + NTEST
        assert len(ids) > held + 60, (i, len(ids))
        test = ids[:held]
        train = ids[held : held + NTRAIN]
        count = len(train)
        sizes.append(count)
        use = np.r_[np.resize(train, NTRAIN), test]
        entries.append({k: v[use] for k, v in d.items()})
        print(i, name, count, held, flush=True)
    result = {k: np.concatenate([d[k] for d in entries]) for k in entries[0]}
    assert len(unique(result)) == sum(sizes) + NOLD * N_LESSONS + len(
        ROWS[N_LESSONS:]
    ) * (NVAL + NTEST)
    np.savez(path, **result)
    w.save_json(
        folder / "maps.json",
        {
            "sha": w.digest(path),
            "pool": sizes,
            "lesson_test": NOLD,
            "validation": NVAL,
            "game_test": NTEST,
        },
    )


def banks(folder):
    path = folder / "maps.npz"
    assert w.read(folder / "maps.json")["sha"] == w.digest(path)
    with np.load(path) as data:
        b = w.from_dict(jax.device_put(dict(data)))
    train, old, val, test = [], [], [], []
    start = 0
    for i in range(len(ROWS)):
        train.append(w.subset(b, slice(start, start + NTRAIN)))
        start += NTRAIN
        if i < N_LESSONS:
            old.append(w.subset(b, slice(start, start + NOLD)))
            start += NOLD
        else:
            val.append(w.subset(b, slice(start, start + NVAL)))
            test.append(w.subset(b, slice(start + NVAL, start + NVAL + NTEST)))
            start += NVAL + NTEST
    assert start == len(b.age)
    return (
        w.combine(train),
        w.combine(old),
        jax.tree.map(lambda *a: j.stack(a), *val),
        jax.tree.map(lambda *a: j.stack(a), *test),
    )


if __name__ == "__main__":
    print(jax.devices()[0].device_kind)
    maps(Path("runs"))
    print([x.age.shape for x in banks(Path("runs"))])
