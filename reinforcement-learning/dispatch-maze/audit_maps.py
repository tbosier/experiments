"""Independent breadth-first checks of every assignment, including actual simulator rollouts."""

import argparse
from functools import partial
from pathlib import Path

import agent
import depot as e
import jax
import jax.numpy as j
import numpy as np
import protocol as d
import world as w


@partial(jax.jit, static_argnames=("mode",))
def solve(m, mode):
    # Flood all free squares backwards from each physical dock. No use of
    # the closed-form route length or the policy's geometry features.
    n = len(m.start)
    x, y = j.indices((9, 9))
    wall = ((x == 2) & (y != m.gates[:, 0, None, None])) | (
        (x == 6) & (y != m.gates[:, 1, None, None])
    )
    locations = j.concatenate([m.docks, m.pickups], 1)
    dock = (x == locations[:, :, 0, None, None]) & (y == locations[:, :, 1, None, None])

    def flood(_, cost):
        border = j.pad(cost, ((0, 0), (0, 0), (1, 1), (1, 1)), constant_values=200)
        cross = j.minimum(
            j.minimum(border[:, :, :-2, 1:-1], border[:, :, 2:, 1:-1]),
            j.minimum(border[:, :, 1:-1, :-2], border[:, :, 1:-1, 2:]),
        )
        return j.where(wall[:, None], 200, j.minimum(cost, cross + 1))

    cost = jax.lax.fori_loop(0, 36, flood, j.where(dock, 0, 200))
    rows = j.arange(n)
    # Decode from what the reader actually sees, independently of the simulator.
    prompts = agent.BOOKS.reshape(24, 4, 5)[m.book, m.orders[:, 0]]
    ids = prompts[:, :4]
    label = ids // 4
    dest = ((m.orders[:, :, None] == label[:, None, :]) * (ids[:, None, :] % 4)).sum(-1)
    if mode == d.FREIGHT:
        pickups = j.broadcast_to(j.arange(4, 8), (n, 4))
        dest = j.stack([pickups, dest], 2).reshape(n, 8)
    stops = locations[rows[:, None], dest]
    origins = j.concatenate([m.start[:, None], stops[:, :-1]], 1)
    legs = cost[rows[:, None], dest, origins[:, :, 0], origins[:, :, 1]]

    def go(_, carry):
        r, won, valid = carry
        task = dest[rows, r.stage]
        ahead = r.pos[:, None, :] + e.MOVE
        inside = ((ahead >= 0) & (ahead < 9)).all(-1)
        candidate = cost[rows[:, None], task[:, None], ahead[:, :, 0], ahead[:, :, 1]]
        action = j.argmin(j.where(inside, candidate, 200), axis=1)
        after, _, done, win, bump = e.step(m, r, action, mode)
        legal = (~bump) & (~done | win)
        return w.where(won, r, after), won | win, valid & (legal | won)

    initial = e.reset(m, rows), j.zeros(n, bool), j.ones(n, bool)
    end, won, legal = jax.lax.fori_loop(0, d.CAP, go, initial)
    return legs, won & legal & (end.age == legs.sum(-1)), e.deadline(m, mode)


def verify(root, mode):
    results = {}
    for name, part in zip(("train", "validation", "test"), e.maps(root), strict=True):
        lengths = []
        limits = []
        for i in range(0, len(part.start), 1024):
            maps = w.subset(part, slice(i, i + 1024))
            legs, ok, cap = jax.device_get(solve(maps, mode))
            assert ok.all() and np.array_equal(
                legs, np.asarray(maps.extended if mode == d.FREIGHT else maps.legs)
            )
            lengths.append(legs.sum(1))
            limits.append(cap)
        a, b = np.concatenate(lengths), np.concatenate(limits)
        results[name] = {
            "n": len(a),
            "mean": float(a.mean()),
            "min": int(a.min()),
            "max": int(a.max()),
            "deadline": float(b.mean()),
        }
        print(name, results[name], flush=True)
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, default=Path("runs"))
    args = cli.parse_args()
    answer = {
        "route": verify(args.root, d.ROUTE),
        "freight": verify(args.root, d.FREIGHT),
    }
    file = args.root / "optimal.json"
    if file.exists():
        assert answer == w.read(file)
    else:
        w.save_json(file, answer)
