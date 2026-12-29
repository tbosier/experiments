"""Compile a 20-byte priority table, stream arrivals through four slots, then read in a new process."""

import argparse
from pathlib import Path

import courier as c
import jax
import jax.numpy as j
import numpy as np
import settings as s
import world as w
from run_study import fresh
from safetensors.numpy import load_file
from world import R

# Keep single-query and full-trajectory inference on FP32 dot products.
jax.config.update("jax_default_matmul_precision", "highest")

METHODS = ("trained", "initial", "last", "marked")


def lookup(p):
    # No episode, future customer, task reward or token role filter is passed in.
    tokens = j.arange(24)[None, :]
    q, k, _ = c.project(p, c.embed(p, tokens))
    questions = q[:, :, 20:] * (s.D // s.HEADS) ** -0.5
    vocabulary = questions @ k[:, :, :20].swapaxes(-1, -2)
    self_score = (questions * k[:, :, 20:]).sum(-1, keepdims=True)
    probs = jax.nn.softmax(j.concatenate([vocabulary, self_score], -1), -1)[..., :20]
    priority = probs.max((0, 1, 2))
    return j.argsort(j.argsort(priority)).astype(j.uint8)


def retain(table, arrivals):
    # Stable descending insertion. The buffer contains only four bytes per
    # episode. A sentinel for empty slots never ranks ahead of observations.
    def step(buf, t):
        data = j.concatenate([buf, t[:, None]], -1)
        scores = j.where(data == 255, -1, table[j.minimum(data, 19)].astype(j.int32))
        order = j.argsort(-scores, axis=-1, stable=True)[:, :4]
        return j.take_along_axis(data, order, axis=-1), None

    empty = j.full((len(arrivals), 4), 255, j.uint8)
    return jax.lax.scan(step, empty, arrivals.T)[0]


@jax.jit
def write_memories(p, p0, arrivals):
    def writer(net):
        rank = lookup(net)
        return rank, retain(rank, arrivals)

    trained, a = jax.vmap(writer)(p)
    initial, b = jax.vmap(writer)(p0)
    last = j.broadcast_to(arrivals[:, -4:], a.shape)
    chosen = j.argsort((arrivals >= 16).astype(j.int32), axis=1, stable=True)[:, :4]
    marked = j.broadcast_to(j.take_along_axis(arrivals, chosen, 1), a.shape)
    return j.stack([trained, initial], 1), j.stack([a, b, last, marked], 1)


def model(root, first):
    path = root / "main" / "transformer" / str(first) / "direct"
    file = path / "end.safetensors"
    assert w.digest(file) == w.read(path / "record.json")["files"][file.name]
    return jax.device_put(load_file(file))


@jax.jit
def shuffle(tokens):
    # Use a common random permutation for all four versions of a question.
    # There are 1024 quartets. Their row indices are specified by the test generator.
    i = j.arange(s.TEST)
    place = 4 ** ((i // 4) % 4)
    index = i - ((i // 16 // place) % 4) * place * 16
    order = R.permutation(
        R.PRNGKey(6321),
        j.broadcast_to(j.arange(tokens.shape[1]), tokens.shape),
        axis=1,
        independent=True,
    )
    return j.take_along_axis(tokens, order[index], axis=1)


def write(root, dest):
    # Only the stream of observations is available to the memory writer.
    notes = np.fromfile(root / "test" / "notes.bin", np.uint8).reshape(-1, 4)
    with np.load(root / "test" / "trials.npz") as z:
        arrivals = shuffle(
            jax.device_put(np.concatenate([notes, 16 + z["road"][:, : s.LONG]], 1))
        )
    dest.mkdir(exist_ok=True, parents=True)
    hashes = {}
    for offset in range(0, len(s.SEEDS), s.GROUP):
        ids = s.SEEDS[offset : offset + s.GROUP]
        initial = fresh("transformer", ids)
        ranks, mem = jax.device_get(
            write_memories(model(root, ids[0]), initial, arrivals)
        )
        # Check online replacement against a stable top-four reference on GPU.
        for i in range(2):
            reference = jax.vmap(
                lambda r: j.take_along_axis(
                    arrivals,
                    j.argsort(-r[arrivals].astype(j.int32), axis=-1, stable=True)[
                        :, :4
                    ],
                    1,
                )
            )(j.array(ranks[:, i]))
            np.testing.assert_array_equal(reference, mem[:, i])
        for k, a in (("tables", ranks), ("memory", mem)):
            file = dest / f"{k}-{ids[0]}.bin"
            file.write_bytes(a.tobytes())
            hashes[file.name] = w.digest(file)
    w.save_json(dest / "files.json", hashes)


@jax.jit
def answer(p, memories, query, noise):
    def one(p, buf):
        tokens = j.concatenate([buf, query[:, None] + 20], axis=1)
        logits, _ = c.forward(p, tokens, "transformer", True)
        return j.argmax(logits[:, 0] + noise, -1).astype(j.uint8)

    return jax.vmap(jax.vmap(one, in_axes=(None, 0)))(p, memories)


def read(root, dest, verify, methods=METHODS):
    with np.load(root / "test" / "trials.npz") as z:
        query, noise, target = z["customer"], z["noise"], z["answer"]
    results = []
    for name, digest in w.read(dest / "files.json").items():
        assert w.digest(dest / name) == digest
    for first in s.SEEDS[:: s.GROUP]:
        p = model(root, first)
        mem = np.fromfile(dest / f"memory-{first}.bin", np.uint8).reshape(
            s.GROUP, 4, s.TEST, 4
        )
        pred = answer(p, jax.device_put(mem), j.array(query), j.array(noise))
        results.append(np.asarray(pred))
    pred = np.concatenate(results)
    if verify:
        np.testing.assert_array_equal(pred, np.load(dest / "answers.npy"))
    else:
        np.save(dest / "answers.npy", pred)
    print(methods, (pred == target).mean((0, 2)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("write", "read", "verify"))
    cli.add_argument("--root", type=Path, default=Path("runs"))
    cli.add_argument("--destination", type=Path)
    args = cli.parse_args()
    dest = args.destination or args.root / "retention"
    if args.mode == "write":
        write(args.root, dest)
    else:
        read(args.root, dest, args.mode == "verify")
