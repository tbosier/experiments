"""Four deliveries through two walls. All map sampling and simulation use JAX on CUDA."""

from itertools import permutations
from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np
import protocol as d
import world as w
from world import R

PERM = j.array(list(permutations(range(4))), j.int32)
MOVE = j.array([[-1, 0], [1, 0], [0, -1], [0, 1]], j.int32)


class Map(NamedTuple):
    gates: jax.Array
    docks: jax.Array
    start: jax.Array
    book: jax.Array
    orders: jax.Array
    legs: jax.Array
    pickups: jax.Array
    extended: jax.Array


class Runner(NamedTuple):
    which: jax.Array
    pos: jax.Array
    stage: jax.Array
    age: jax.Array


def distance(a, b, gates):
    # Route through the mandatory openings in order, with free movement in each aisle.
    left = j.minimum(a[..., 0], b[..., 0])
    right = j.maximum(a[..., 0], b[..., 0])
    first = j.where(a[..., 0] <= b[..., 0], a[..., 1], b[..., 1])
    last = j.where(a[..., 0] <= b[..., 0], b[..., 1], a[..., 1])
    total = right - left
    for i, x in enumerate((2, 6)):
        went = (left <= x) & (right >= x)
        total += j.where(went, abs(first - gates[..., i]), 0)
        first = j.where(went, gates[..., i], first)
    return total + abs(last - first)


def destinations(m):
    return j.take_along_axis(PERM[m.book], m.orders, axis=-1)


def make(key):
    n = d.TRAIN + d.VALID + d.TEST + 4096
    k = R.split(key, 7)
    gates = R.randint(k[0], (n, 2), 1, 8)
    outer = R.randint(k[1], (n, 2), 0, 18)
    left = j.stack([outer[:, 0] // 9, outer[:, 0] % 9], -1)
    right = j.stack([outer[:, 1] // 9 + 7, outer[:, 1] % 9], -1)
    mid = jax.lax.top_k(R.uniform(k[2], (n, 27)), 2)[1]
    center = j.stack([mid // 9 + 3, mid % 9], -1)
    docks = j.stack([left, right, center[:, 0], center[:, 1]], 1)
    cells = j.arange(81)
    ids = docks[:, :, 0] * 9 + docks[:, :, 1]
    ok = (
        (cells // 9 != 2)
        & (cells // 9 != 6)
        & ~(cells[None, None, :] == ids[:, :, None]).any(1)
    )
    spawn = j.where(ok, R.uniform(k[3], (n, 81)), -1.0).argmax(-1)
    start = j.stack([spawn // 9, spawn % 9], -1)
    docks = j.take_along_axis(docks, PERM[R.randint(k[4], (n,), 0, 24)][:, :, None], 1)
    book = R.randint(k[5], (n,), 0, 24)
    orders = PERM[R.randint(k[6], (n,), 0, 24)]
    target = j.take_along_axis(PERM[book], orders, axis=1)
    stops = j.take_along_axis(docks, target[:, :, None], axis=1)
    legs = distance(
        j.concatenate([start[:, None], stops[:, :-1]], axis=1), stops, gates[:, None]
    )
    free = ok & (cells != spawn[:, None])
    pickup_ids = jax.lax.top_k(
        j.where(free, R.uniform(R.fold_in(key, 81), (n, 81)), -1.0), 4
    )[1]
    pickups = j.stack([pickup_ids // 9, pickup_ids % 9], -1)
    trip = j.stack([pickups, stops], 2).reshape(n, 8, 2)
    extended = distance(
        j.concatenate([start[:, None], trip[:, :-1]], axis=1), trip, gates[:, None]
    )
    return Map(gates, docks, start, book, orders, legs, pickups, extended)


def canonical(a):
    ids = a.docks[:, :, 0] * 9 + a.docks[:, :, 1]
    return np.concatenate([a.gates, np.sort(ids, axis=1)], axis=1)


def maps(root):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "layouts.npz"
    if not path.exists():
        a = jax.device_get(jax.jit(make)(R.PRNGKey(89715)))
        idx = np.sort(np.unique(canonical(a), axis=0, return_index=True)[1])[
            : d.TRAIN + d.VALID + d.TEST
        ]
        assert len(idx) == d.TRAIN + d.VALID + d.TEST
        np.savez(path, **{k: v[idx] for k, v in a._asdict().items()})
        w.save_json(
            root / "layouts.json",
            {"sha": w.digest(path), "train": d.TRAIN, "valid": d.VALID, "test": d.TEST},
        )
    assert w.digest(path) == w.read(root / "layouts.json")["sha"]
    with np.load(path) as z:
        a = Map(**dict(z))
    n = d.TRAIN + d.VALID + d.TEST
    assert len(np.unique(canonical(a), axis=0)) == n and a.legs.min() >= 1
    bank = jax.device_put(a)
    return tuple(
        w.subset(bank, slice(l, r))
        for l, r in [(0, d.TRAIN), (d.TRAIN, d.TRAIN + d.VALID), (d.TRAIN + d.VALID, n)]
    )


def reset(bank, ids):
    return Runner(ids, bank.start[ids], j.zeros_like(ids), j.zeros_like(ids))


def allowed(pos, gates):
    x, y = pos[..., 0], pos[..., 1]
    return (
        (x >= 0)
        & (x < 9)
        & (y >= 0)
        & (y < 9)
        & ((x != 2) | (y == gates[..., 0]))
        & ((x != 6) | (y == gates[..., 1]))
    )


def objective(m, r, mode):
    index = j.where(mode >= d.FREIGHT, r.stage // 2, r.stage)
    name = j.take_along_axis(m.orders, index[..., None], axis=-1)[..., 0]
    site = j.take_along_axis(m.pickups, index[..., None, None], axis=-2)[..., 0, :]
    need = (mode >= d.FREIGHT) & (r.stage % 2 == 0)
    return name, site, need


def count(mode):
    return j.where(mode == d.LESSON, 1, j.where(mode >= d.FREIGHT, 8, 4))


def deadline(m, mode):
    optimal = j.where(
        mode == d.LESSON,
        m.legs[..., 0],
        j.where(mode >= d.FREIGHT, m.extended.sum(-1), m.legs.sum(-1)),
    )
    return j.minimum(d.CAP, optimal + (optimal + 1) // 2 + 4)


def step(m, r, action, mode):
    name, site, need = objective(m, r, mode)
    dock = PERM[m.book, name]
    target = j.take_along_axis(m.docks, dock[..., None, None], axis=-2)[..., 0, :]
    goal = j.where(need[..., None], site, target)
    attempt = r.pos + MOVE[action]
    valid = allowed(attempt, m.gates)
    after = j.where(valid[..., None], attempt, r.pos)
    made = (after == goal).all(-1)
    stage = r.stage + made
    won = stage >= count(mode)
    age = r.age + 1
    done = won | (age >= deadline(m, mode))
    progress = distance(r.pos, goal, m.gates) - distance(after, goal, m.gates)
    reward = made.astype(j.float32) + j.where(
        mode == d.EVENTS, 0.0, 0.08 * progress - 0.01
    )
    return (
        Runner(r.which, after, j.minimum(stage, count(mode) - 1), age),
        reward,
        done,
        won,
        ~valid,
    )
