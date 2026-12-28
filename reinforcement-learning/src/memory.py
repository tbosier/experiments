"""Tabular Q at the skill interface. Keep observed successes and visits for each pair of bits."""

import argparse
import json
from pathlib import Path

import numpy as np

from compose import BATCH, PROBES, bundle, order_of_tasks
from rules import FULL, label
from skill import encode, values


def decode(question, readers):
    tags, codes, y = question
    rows = np.arange(len(y))[:, None, None, None]
    pred = readers[:, rows, np.arange(2), tags[:, :, None, :], codes].astype(np.int64)
    return 2 * pred[..., 0] + pred[..., 1], y


def choose(memory, context, bits):
    k, n = memory.shape[:2]
    q = values(memory)[np.arange(k)[:, None], np.arange(n)[None, :], context]
    return np.take_along_axis(q[:, :, None, :], bits, axis=3).argmax(3)


def update(memory, context, question, draws):
    bits, answer = question
    greedy = choose(memory, context, bits)
    actions = np.where(draws < 4, draws, greedy)
    observed = np.take_along_axis(bits, actions[..., None], axis=3)[..., 0]
    successes = actions == answer
    for code in range(4):
        mask = observed == code
        index = (
            np.arange(len(memory))[:, None],
            np.arange(len(context))[None, :],
            context,
            code,
        )
        memory[index + (0,)] += (mask & successes).sum(2).astype(np.uint16)
        memory[index + (1,)] += mask.sum(2).astype(np.uint16)


def study(readers, seeds, rng_seed, split):
    # Exactly the same question and exploration streams as the neural comparison.
    order = order_of_tasks(seeds)
    rng = np.random.default_rng([rng_seed, seeds[0]])
    rng_test = np.random.default_rng([rng_seed + 1, seeds[0]])
    tests = [
        decode(bundle(rng_test, order[:, i], 256, split), readers) for i in range(4)
    ]
    counts = np.zeros((len(readers), len(seeds), 4, 4, 2), dtype=np.uint16)

    def score(i, memory):
        inputs, y = tests[i]
        return (choose(memory, order[:, i], inputs) == y).mean(2)

    history = []
    for i in range(4):
        trajectory = []
        for step in range(PROBES[-1] + 1):
            if step in PROBES:
                trajectory.append(score(i, counts))
            if step == PROBES[-1]:
                break
            questions = decode(bundle(rng, order[:, i], BATCH, "adapt"), readers)
            draws = rng.integers(8, size=(len(seeds), BATCH))
            update(counts, order[:, i], questions, draws)
        history.append(np.stack(trajectory, axis=2))
    curves = np.stack(history, axis=2)
    final = np.stack([score(i, counts) for i in range(4)], axis=2)
    np.testing.assert_array_equal(final, curves[..., -1])
    np.testing.assert_array_equal(
        counts[..., 1].sum(3), np.full(counts.shape[:3], PROBES[-1] * BATCH)
    )
    return counts, curves


def learn(root):
    cfg = json.loads((root / "composition" / "run.json").read_text())
    nav = json.loads((root / "navigation" / "run.json").read_text())
    n = nav["seeds"]
    readers = np.unpackbits(
        np.fromfile(root / "navigation" / "readers.bin", np.uint8), bitorder="little"
    ).reshape(nav["reader_shape"])
    block = cfg["block"]
    outputs = []
    for first in range(0, n, block):
        split = "discovery" if first < n // 2 else "confirmation"
        outputs.append(
            study(
                readers[:, first : first + block],
                range(first, first + block),
                cfg["rng"],
                split,
            )
        )
    memory, curve = [
        np.concatenate(group, axis=1) for group in zip(*outputs, strict=True)
    ]
    # The first connective is AND. Only here, after training, do we compare
    # the learned pass/fail mapping with the earlier handcrafted rule.
    conjunction = values(memory)[:, :, 0] > 0.5
    match = (conjunction == np.array([False, False, False, True])).all(2)
    path = root / "composition" / "memory.npz"
    np.savez_compressed(path, counts=memory, curve=curve, match=match)
    np.testing.assert_array_equal(np.load(path)["counts"], memory)
    print("Confirmation scores", curve[:, n // 2 :].mean((1, 2)).round(4))
    print("Recovered AND per bank", match[:, n // 2 :].sum(1))
    print("Bytes per controller", memory[0, 0].nbytes)
    reference = np.load(root / "composition" / "scores.npz")["curve"]
    print(
        "Neural comparator",
        reference[cfg["methods"].index("head/" + label(FULL)), n // 2 :]
        .mean((0, 1))
        .round(4),
    )

    # Export the first agent in the confirmation cohort.
    (root / "composition" / "skill.bin").write_bytes(
        encode(readers[0, n // 2], memory[0, n // 2])
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    learn(args.root)
