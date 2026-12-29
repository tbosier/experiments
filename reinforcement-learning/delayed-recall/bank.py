"""Make a balanced set of unseen tests and write the four observations before seeing a query."""

import argparse
from pathlib import Path

import courier as c
import jax
import jax.numpy as j
import numpy as np
import settings as s
import world as w
from world import R


@jax.jit
def trials():
    # Every assignment of four codes, every query, and each position for
    # the queried note. Other notes have a fresh random order.
    idx = j.arange(s.TEST)
    values = idx // 16
    query = (idx // 4) % 4
    position = idx % 4
    assignments = (values[:, None] // (4 ** j.arange(4))) % 4
    # Match road, note order and action noise within each group of four.
    # Only the code for the queried customer changes within the group.
    base = values - assignments[idx, query] * (4**query)
    context = base * 16 + idx % 16
    others = R.permutation(
        R.PRNGKey(83040),
        j.broadcast_to(j.arange(1, 4), (s.TEST, 3)),
        axis=1,
        independent=True,
    )[context]
    ranks = (j.arange(4)[None, :] - position[:, None]) % 4
    offsets = j.take_along_axis(j.pad(others, ((0, 0), (1, 0))), ranks, 1)
    tags = (query[:, None] + offsets) % 4
    notes = tags * 4 + j.take_along_axis(assignments, tags, 1)
    road = R.randint(R.PRNGKey(83041), (s.TEST, max(s.GAPS)), 0, 4)[context]
    noise = R.gumbel(R.PRNGKey(83042), (s.TEST, 4))[context]
    return (
        notes.astype(j.uint8),
        road.astype(j.uint8),
        query.astype(j.uint8),
        assignments[idx, query].astype(j.uint8),
        noise,
    )


def build(folder):
    assert s.TEST == 4096
    folder.mkdir(parents=True, exist_ok=True)
    notes, road, customer, answer, noise = jax.device_get(trials())
    # Only the arrival-order observation bytes enter the saved memory.
    (folder / "notes.bin").write_bytes(notes.tobytes())
    (folder / "fifo.bin").write_bytes((16 + road[:, s.LONG - 4 : s.LONG]).tobytes())
    np.savez(
        folder / "trials.npz", road=road, customer=customer, answer=answer, noise=noise
    )
    w.save_json(
        folder / "files.json",
        {
            name: w.digest(folder / name)
            for name in ["notes.bin", "fifo.bin", "trials.npz"]
        },
    )


def load(folder):
    for name, sha in w.read(folder / "files.json").items():
        assert w.digest(folder / name) == sha
    notes = np.fromfile(folder / "notes.bin", dtype=np.uint8).reshape(s.TEST, 4)
    fifo = np.fromfile(folder / "fifo.bin", dtype=np.uint8).reshape(s.TEST, 4)
    with np.load(folder / "trials.npz") as z:
        road, customer, answer, noise = (
            z[k] for k in ("road", "customer", "answer", "noise")
        )
    np.testing.assert_array_equal(
        np.sort(notes // 4, axis=1), np.broadcast_to(np.arange(4), notes.shape)
    )
    np.testing.assert_array_equal(
        (notes[np.arange(s.TEST), np.arange(s.TEST) % 4] // 4), customer
    )
    np.testing.assert_array_equal(
        (notes[np.arange(s.TEST), np.arange(s.TEST) % 4] % 4), answer
    )
    np.testing.assert_array_equal(fifo, 16 + road[:, s.LONG - 4 : s.LONG])
    return jax.device_put((c.Game(notes, road, customer, answer), noise, fifo))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("runs/test"))
    folder = cli.parse_args().out
    build(folder)
    game, _, _ = load(folder)
    print(game.notes.shape, game.notes.nbytes, "payload bytes")
