"""Independent CPU checks of archived policies and held-out rewards."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from compose import bundle, order_of_tasks
from locks import LockedWorld, rooms
from rules import PAIRS
from skill import CONNECTIVES, Skill, encode
from tasks import unpack_actions


def verify_memory(root, readers):
    cfg = json.loads((root / "composition" / "run.json").read_text())
    data = dict(np.load(root / "composition" / "memory.npz"))
    n = readers.shape[1]
    size = cfg["block"]
    for first in range(0, n, size):
        seeds = range(first, first + size)
        contexts = order_of_tasks(seeds)
        rng = np.random.default_rng([cfg["rng"] + 1, first])
        pool = "discovery" if first < n // 2 else "confirmation"
        for stage in range(4):
            tags, codes, answer = bundle(rng, contexts[:, stage], 256, pool)
            for j, s in enumerate(seeds):
                options = np.empty((256, 4, 4), dtype=int)
                options[:, :, ::2] = tags[j, :, None, :]
                options[:, :, 1::2] = codes[j]
                for method in range(3):
                    binary = encode(readers[method, s], data["counts"][method, s])
                    if method == 0 and s == n // 2:
                        assert (
                            binary == (root / "composition" / "skill.bin").read_bytes()
                        )
                    task = CONNECTIVES[contexts[j, stage]]
                    choice = Skill(binary).scores(task, options).argmax(1)
                    score = (choice == answer[j]).mean()
                    assert score == data["curve"][method, s, stage, -1]
                    if method == 0 and s == n // 2 and stage == 0:
                        print(
                            "Example",
                            task,
                            *options[0].flatten(),
                            "| answer",
                            answer[j, 0] + 1,
                            "| prediction",
                            choice[0] + 1,
                        )
    print(
        f"Verified {n * 3 * 4 * 256:,} held-out menus through portable policy inference.",
        flush=True,
    )


def walk(edges, goals, starts, actions):
    """Direct simulation of every start. The goal is absorbing for evaluation."""
    moves = edges.shape[1]
    idx = np.arange(len(edges))[:, None]
    pos = starts
    for _ in range(moves):
        nxt = edges[idx, pos, actions[idx, pos]]
        pos = np.where(pos == goals, pos, nxt)
    return (pos == goals).mean(1)


def verify(root):
    torch.set_num_threads(4)
    nav = root / "navigation"
    cfg = json.loads((root / "run.json").read_text())
    info = json.loads((nav / "run.json").read_text())
    data = dict(np.load(nav / "navigation.npz"))
    n = info["seeds"]
    methods = info["methods"]
    k = len(methods)
    readers = (
        np.unpackbits(np.fromfile(nav / "readers.bin", np.uint8), bitorder="little")
        .reshape(info["reader_shape"])
        .astype(bool)
    )
    verify_memory(root, readers)
    for i in range(info["length"]):
        edges = data["edges"][i]
        np.testing.assert_array_equal(
            edges, np.stack([rooms(s, i + 1).edges for s in range(n)])
        )
        actions = unpack_actions((nav / f"stage_{i + 1:02}.bin").read_bytes()).reshape(
            k, n, -1
        )
        for m in range(k):
            scores = walk(edges, data["goals"][i], data["valid"][i], actions[m])
            np.testing.assert_allclose(scores, data["curves"][i, m, :, -1], atol=1e-6)
    print(
        f"Replayed {k * n * info['length']:,} packed navigation policies from all 31 starts.",
        flush=True,
    )
    pair = {
        key: t[cfg["retained"].index(PAIRS)]
        for key, t in load_file(root / "curricula.safetensors").items()
    }
    for stage in {1, info["length"]}:
        weights = load_file(nav / f"stage_{stage:02}.safetensors")
        for start in range(0, n, 16):
            s = slice(start, min(n, start + 16))
            params = {
                key: t.view(k, n, *t.shape[1:])[:, s].flatten(0, 1)
                for key, t in weights.items()
            }
            for repeat in (0, 1):
                w = LockedWorld(
                    range(s.start, s.stop),
                    stage,
                    torch.device("cpu"),
                    readers[:, s],
                    {key: t[s] for key, t in pair.items()},
                    methods,
                    repeat,
                    n // 2,
                )
                score, _ = w.test(params)
                expected = (
                    data["recoded"][stage - 1, :, s]
                    if repeat
                    else data["curves"][stage - 1, :, s, -1]
                )
                np.testing.assert_allclose(score, expected, atol=1e-6)
        print(
            f"Verified neural checkpoints on original and redrawn stage {stage}.",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    verify(p.parse_args().root)
