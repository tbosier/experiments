"""Exploratory diagnostic, added after the pilot. Shorten memory at inference without retraining."""

import argparse
from pathlib import Path

import design as d
import jax
import jax.numpy as j
import numpy as np
import pilot as p
import workshop as env
import world as w
from courses import TARGETS
from safetensors.numpy import load_file
from study import duplicate, evaluate
from world import R

WINDOWS = (1, 2, 4, 8, 16, 32)
WIDTH = max(WINDOWS)


@jax.jit
def windowed(params, board, seed, limit):
    n = len(board.age)
    noise = R.gumbel(R.PRNGKey(seed), (env.LIMIT, n, 6))

    def one(net):
        # In row k, retain the state we would have obtained starting k+1 moves ago.
        # All rows consume the same actual observation, action and reward history.
        def advance(i, state):
            b, memory, prev, r, alive, steps = state
            x = p.encode(net, env.observe(b), prev, r) @ net["gx"] + net["gb"]
            previous = j.concatenate([j.zeros_like(memory[:1]), memory[:-1]], axis=0)
            new, _ = p.gru(net, previous, (x, prev == 6))
            logits, _ = p.heads(net, new[limit - 1])
            action = j.argmax(logits + noise[i], -1).astype(j.int32)
            after, reward, done, _ = env.step(b, action)
            return (
                after,
                new,
                action,
                reward,
                alive & ~done,
                j.where(alive & (reward > 0), i + 1, steps),
            )

        c = p.blank(board)
        start = (
            board,
            j.zeros((WIDTH, n, p.H)),
            c.prev,
            c.reward,
            j.ones(n, bool),
            j.zeros(n, j.int32),
        )
        return jax.lax.fori_loop(0, env.LIMIT, advance, start)[-1].astype(j.uint8)

    return jax.vmap(one)(params)


def main(folder, out):
    tests = env.banks(folder)[-1]
    results = []
    for first in d.SEEDS[:: d.GROUP]:
        root = folder / "main" / str(first)
        model = root / "full" / "policy.safetensors"
        assert (
            w.digest(model)
            == w.read(model.parent / "record.json")["hashes"][model.name]
        )
        params = jax.device_put(load_file(model))
        batch = []
        for idx, t in enumerate(TARGETS):
            b = w.subset(tests, idx)
            seed = 60200 + t
            original = evaluate(params, duplicate(b), [seed] * d.GROUP)
            with np.load(root / "games" / f"{t}-full" / "data.npz") as z:
                np.testing.assert_array_equal(original, z["zero"])
            game = [
                np.asarray(windowed(params, b, j.int32(seed), j.int32(k)))
                for k in WINDOWS
            ] + [original]
            # For trajectories completed inside the window, the history should be identical.
            for k, x in zip(WINDOWS, game[:-1], strict=True):
                inside = ((original > 0) & (original <= k)) | ((x > 0) & (x <= k))
                np.testing.assert_array_equal(x[inside], original[inside])
            batch.append(np.stack(game, axis=1))
            print(first, t, (np.array(game) > 0).mean((1, 2)).round(3), flush=True)
        results.append(np.stack(batch, axis=1))
    out.parent.mkdir(exist_ok=True, parents=True)
    np.savez(
        out,
        steps=np.concatenate(results),
        windows=[*WINDOWS, env.LIMIT],
        seeds=d.SEEDS,
        games=TARGETS,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs"))
    cli.add_argument("--out", type=Path, default=Path("runs/context.npz"))
    a = cli.parse_args()
    main(a.root, a.out)
