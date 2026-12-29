"""Replay complete policies, then remove access to their recent history at test time."""

from pathlib import Path

import confirm
import evaluate as ev
import jax
import jax.numpy as j
import numpy as np
import pilot as p
import sleep
import world as w
from world import R, Tiles

MODES = ("intact", "no_hidden", "no_history")
SHOW = 6


def trial(params, board, mode):
    n = len(board.age)
    noise = R.gumbel(R.PRNGKey(ev.TEST), (288, n, 6))

    def one(net):
        def tick(c, x):
            b = c.board
            obs = w.observe(b)
            prev = j.where(mode == 2, 6, c.prev)
            h, logits, _ = p.act(net, j.where(mode == 0, c.h, 0.0), obs, prev, c.reward)
            a = j.argmax(logits + x, -1).astype(j.int32)
            nxt, r, _done, opened = w.step(b, a)
            pos = b.agent.position
            held = b.agent.pocket[:, 0]
            released = (held == Tiles.KEY) & (nxt.agent.pocket[:, 0] == Tiles.EMPTY)
            idx = pos[:, 0] * 11 + pos[:, 1]
            grid = b.grid[:SHOW, :, :, 0]
            key = (grid.reshape(SHOW, -1) == Tiles.KEY).argmax(1)
            door = grid[:, :, 5].max(1)
            snapshot = j.stack(
                (
                    idx[:SHOW],
                    b.agent.direction[:SHOW],
                    held[:SHOW],
                    key,
                    door,
                    a[:SHOW],
                ),
                1,
            ).astype(j.uint8)
            events = j.stack(
                [
                    r > 0,
                    opened,
                    released,
                    (a == 3) & (held == Tiles.KEY),
                    (a == 4) & (held == Tiles.EMPTY),
                    idx % 11 == 5,
                ],
                -1,
            )
            return p.Carry(nxt, h, a, r), (events, snapshot)

        _, (events, frames) = jax.lax.scan(tick, p.blank(board), noise)
        hit, door, drop, attempt, empty, enter = j.moveaxis(events, -1, 0)
        steps = j.arange(288)[:, None] + 1

        def first(t):
            return j.where(t, steps, 289).min(0)

        end = first(hit)
        before = steps <= end
        freed = first(drop & (steps > first(door)))
        stats = j.stack(
            [
                end <= 288,
                j.minimum(end, 288),
                first(door) <= 288,
                freed <= 288,
                ((steps < first(door)) & drop & before).sum(0),
                (empty & before).sum(0),
                (attempt & before).sum(0),
                first(enter) < freed,
                (attempt & (steps < freed) & (steps > first(door)) & before).any(0),
            ],
            -1,
        )
        return stats, frames.swapaxes(0, 1)

    return jax.vmap(one)(params)


def run(root):
    out = root / "probe"
    out.mkdir(parents=True, exist_ok=True)
    _, _, tests = w.banks(root / "maps")
    fn = jax.jit(trial)
    viewer = {"modes": MODES, "cases": []}
    for phase, seeds, test in (
        ("main", (301, 304), tests[-1]),
        (
            "confirmation",
            confirm.SEEDS[::3],
            confirm.held_out(root / "confirmation")[1],
        ),
    ):
        for base in seeds:
            source = root / phase / f"full-{base}"
            net = sleep.load_net(source, p.BUDGET)
            with np.load(source / "scores-512.npz") as file:
                expected = file["test"]
            measures = []
            for mode in range(3):
                stats, frames = jax.device_get(fn(net, test, mode))
                if mode == 0:
                    # Exact inclusion of every task, including any unsuccessful students.
                    assert np.array_equal(stats[:, :, :2], expected[:, :, :2]), (
                        phase,
                        base,
                        np.sum(stats[:, :, 0] != expected[:, :, 0]),
                    )
                    assert np.array_equal(stats[:, :, 2:4], expected[:, :, 3:5] > 0)
                    assert np.array_equal(stats[:, :, 4:6], expected[:, :, [8, 7]])
                measures.append(stats)
                if phase == "main":
                    for i in range(3):
                        for m in range(SHOW):
                            seq = frames[i, m, : stats[i, m, 1]]
                            viewer["cases"].append(
                                {
                                    "seed": base + i,
                                    "layout": m,
                                    "mode": mode,
                                    "win": bool(stats[i, m, 0]),
                                    "frames": seq.tolist(),
                                }
                            )
            arr = np.stack(measures)
            np.savez(out / f"{phase}-{base}.npz", stats=arr)
            print(
                phase,
                base,
                "intact / no hidden / no history",
                arr[:, :, :, 0].mean(2).round(3).tolist(),
                flush=True,
            )
    viewer["maps"] = np.asarray(tests[-1].grid[:SHOW]).tolist()
    import json

    (out / "traces.json").write_text(json.dumps(viewer, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    run(Path("runs"))
