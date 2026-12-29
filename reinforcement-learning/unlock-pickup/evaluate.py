"""Test on fixed layouts with reproducible random numbers for each decision."""

import jax
import jax.numpy as j
import pilot as p
import world as w
from world import R, Tiles
from xminigrid.core.constants import DIRECTIONS, PICKABLE

COLUMNS = (
    "success",
    "length",
    "key",
    "open",
    "free",
    "doorway",
    "far_room",
    "empty_drops",
    "early_drops",
    "blocked_pickups",
    "return",
)
VAL = 325066
TEST = 720053


def evaluator(params, board, seed, sampling):
    # All arms share the same layout, orientation and per-step action noise.
    noise = R.gumbel(R.PRNGKey(seed), (288, len(board.age), 6)) * sampling

    def one(net):
        def advance(i, state):
            c, alive, stats = state
            b = c.board
            h, logits, _ = p.act(net, c.h, w.observe(b), c.prev, c.reward)
            act = j.argmax(logits + noise[i], axis=-1).astype(j.int32)
            new, r, done, opened = w.step(b, act)
            old = b.agent.pocket[:, 0]
            now = new.agent.pocket[:, 0]
            dropped = (old == Tiles.KEY) & (now == Tiles.EMPTY)
            unlocked = stats[:, 3] > 0
            ahead = b.agent.position + DIRECTIONS[b.agent.direction]
            tile = b.grid[j.arange(len(old)), ahead[:, 0], ahead[:, 1], 0]
            blocked = (act == 3) & (old != Tiles.EMPTY) & j.isin(tile, PICKABLE)

            def first(col, cond):
                return j.where((stats[:, col] == 0) & cond, i + 1, stats[:, col])

            check = j.stack(
                [
                    r > 0,
                    j.full_like(r, i + 1),
                    first(2, now == Tiles.KEY),
                    first(3, opened),
                    first(4, dropped & unlocked),
                    first(5, new.agent.position[:, 1] == 5),
                    first(6, new.agent.position[:, 1] > 5),
                    stats[:, 7] + ((act == 4) & (old == Tiles.EMPTY)),
                    stats[:, 8] + (dropped & ~unlocked),
                    stats[:, 9] + blocked,
                    r,
                ],
                axis=-1,
            )
            return (
                p.Carry(new, h, act, r),
                alive & ~done,
                j.where(alive[:, None], check, stats),
            )

        n = len(board.age)
        initial = (p.blank(board), j.ones(n, bool), j.zeros((n, len(COLUMNS))))
        return jax.lax.fori_loop(0, 288, advance, initial)[2]

    return jax.vmap(one)(params)


evaluate = jax.jit(evaluator)


def lesson_bank(test):
    # Navigation has only 60 possible initial poses. Evaluate all 16 held out.
    return w.combine(test[:-1])
