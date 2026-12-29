"""An independent, privileged puzzle solver. Used solely to audit map feasibility on GPU."""

from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import workshop as env
import world as w
from world import Tiles as T
from xminigrid.core.constants import DIRECTIONS


def choose(b):
    g = b.grid[:, :, 0]
    y, x = j.indices(g.shape)
    pos = b.agent.position
    held = b.agent.pocket[0]
    obj = b.goal[0]
    walkable = (g == T.FLOOR) | (g == T.DOOR_OPEN) | (g == T.GOAL)
    # Find a legal way to solve this scene with complete information.
    # The agent under test never gets access to these instructions.
    tile = j.array(
        [T.GOAL, T.BALL, T.DOOR_CLOSED, T.STAR, T.HEX, T.PYRAMID, T.STAR, T.BALL]
    )[obj]
    tile = j.where((tile == T.HEX) & (held != T.SQUARE), T.SQUARE, tile)
    tile = j.where((g == T.DOOR_CLOSED).any(), T.DOOR_CLOSED, tile)
    tile = j.where(
        (g == T.DOOR_LOCKED).any(), j.where(held == T.KEY, T.DOOR_LOCKED, T.KEY), tile
    )
    tile = j.where(
        ((g == T.PYRAMID) & (x >= 4)).any() & ((b.goal[1] == 5) | (b.goal[1] == 6)),
        T.PYRAMID,
        tile,
    )
    star_first = ((g == T.STAR) & (x < 5)).any()
    tile = j.where(star_first, T.STAR, tile)
    pickup = (
        (tile == T.SQUARE) | (tile == T.KEY) | (tile == T.BALL) | (tile == T.PYRAMID)
    )
    drop = pickup & (held != T.EMPTY)
    possible = (x == 1) | ((x == 4) & (g[:, 5:6] == T.WALL) & (b.goal[1] < 5))
    corners = (
        possible
        & ((y == 1) | (y == 4))
        & (g == T.FLOOR)
        & ((y != pos[0]) | (x != pos[1]))
    )
    target = j.where(drop, corners, (g == tile) & (~star_first | (x < 5)))
    action = j.where(
        drop | (tile == T.HEX), 4, j.where(pickup, 3, j.where(tile == T.GOAL, 0, 5))
    )

    # Flood backwards from targets. Walls never become routes.
    def spread(_, d):
        nearby = j.minimum(
            j.minimum(j.roll(d, 1, 0), j.roll(d, -1, 0)),
            j.minimum(j.roll(d, 1, 1), j.roll(d, -1, 1)),
        )
        return j.where(walkable, j.minimum(d, nearby + 1), d)

    dist = jax.lax.fori_loop(0, 18, spread, j.where(target, 0, 99))
    adj = pos + DIRECTIONS
    ds = dist[adj[:, 0], adj[:, 1]]
    best = j.argmin(ds)
    turn = (best - b.agent.direction) % 4
    return j.where(
        turn == 0, j.where(ds[best] == 0, action, 0), j.where(turn == 3, 2, 1)
    )


@jax.jit
def verify(board):
    n = len(board.age)

    def advance(state):
        b, alive, won, count = state
        a = jax.vmap(choose)(b)
        nxt, r, done, _ = env.step(b, a)
        return (
            w.where(alive, nxt, b),
            alive & ~done,
            won | (alive & (r > 0)),
            count + (alive & (a >= 3)),
        )

    init = board, j.ones(n, bool), j.zeros(n, bool), j.zeros(n, j.int32)
    result, _, won, count = jax.lax.while_loop(lambda s: j.any(s[1]), advance, init)
    return won, result.age, count


def main():
    folder = Path("runs")
    env.maps(folder)
    with np.load(folder / "maps.npz") as data:
        host = dict(data)
    n = len(host["age"])
    idx = env.unique(host)
    b = w.from_dict(jax.device_put(host))
    assert len(idx) == sum(w.read(folder / "maps.json")["pool"]) + 24 * env.NOLD + 9 * (
        env.NVAL + env.NTEST
    )
    from courses import MIN_INTERACTIONS

    ans = {}
    for i in range(33):
        chosen = idx[host["task"][idx] == i]
        boards = w.subset(b, np.resize(chosen, env.NTRAIN + 512))
        won, age, cnt = [np.asarray(a)[: len(chosen)] for a in verify(boards)]
        print(
            i,
            len(chosen),
            int(won.sum()),
            int(age.max()),
            int(cnt.min()),
            int(cnt.max()),
            flush=True,
        )
        if not won.all():
            print("Check maps", chosen[~won][:10], flush=True)
        if i >= 24:
            assert cnt.min() >= MIN_INTERACTIONS[i - 24]
        ans[i] = [
            len(chosen),
            int(won.sum()),
            int(age.max()),
            int(cnt.min()),
            int(cnt.max()),
        ]
    assert all(a == b for a, b, *_ in ans.values())
    w.save_json(
        folder / "solvability.json", {"slots": n, "unique": len(idx), "rows": ans}
    )


if __name__ == "__main__":
    main()
