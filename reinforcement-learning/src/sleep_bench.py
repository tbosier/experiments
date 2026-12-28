"""Compare the two actual sleep quiz policies on the same CPU and same questions."""

import os

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import json
import time
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from compose import bundle
from skill import Skill, values
from sleep_agent import CONNECTIVES, controller, read_clauses

ROOT = Path(__file__).resolve().parent.parent


def quiz(seed):
    for task, name in enumerate(CONNECTIVES):
        rng = np.random.default_rng([64, task, seed + 3])
        tags, codes, y = bundle(rng, np.array([task]), 256, "confirmation")
        choices = np.empty((256, 4, 4), int)
        choices[:, :, ::2] = tags[0, :, None, :]
        choices[:, :, 1::2] = codes[0]
        yield name, choices, y[0]


def read_table(scores, task, clauses):
    a, b = clauses
    return scores[CONNECTIVES.index(task), 2 * a + b]


def measure(methods, rows, batch, rounds):
    # Warm data, alternate ordering. Timed calls include choosing the best of four.
    rng = np.random.default_rng(1073)
    observations = {k: [] for k in methods}
    order = list(methods)
    for r in range(rounds + 2):
        rng.shuffle(order)
        for name in order:
            fn = methods[name]
            start = time.perf_counter_ns()
            for args in rows:
                fn(*args).argmax(-1)
            elapsed = time.perf_counter_ns() - start
            if r >= 2:
                observations[name].append(elapsed / len(rows) / batch / 1000)
    return observations


def run(out, rounds):
    out.mkdir(parents=True, exist_ok=True)
    path = ROOT / "sleep/logic_agent.safetensors"
    model = load_file(str(path))
    reader = {k: v for k, v in model.items() if k.startswith("reader.")}
    head = {k: v for k, v in model.items() if k.startswith("controller.")}
    with np.load(ROOT / "curricula/composition/memory.npz") as z:
        counts = z["counts"][0, 64]
    q = values(counts).astype(np.float32)
    # Store either 16 means or 16 pairs of 16-bit counts.
    assert counts.nbytes == q.nbytes == 64
    np.testing.assert_array_equal(
        np.sign(q[:, :, None] - q[:, None, :]),
        np.sign(values(counts)[:, :, None] - values(counts)[:, None, :]),
    )
    memo = out / "lookup.safetensors"
    save_file({**reader, "means": q}, str(memo))
    packed_path = ROOT / "curricula/composition/skill.bin"
    packed = Skill(packed_path.read_bytes())
    np.testing.assert_array_equal(packed.q, values(counts))
    with np.load(ROOT / "sleep/logic.npz") as z:
        quizzes = list(quiz(int(z["seed"])))
        scores = z["accuracy"][-1, 1, 64]
        teacher = z["teacher"][64]
    heads = {
        "lookup": lambda task, b: read_table(q, task, b),
        "integrated": lambda task, b: controller(head, task, b),
    }
    methods = {
        "lookup": lambda task, x: read_table(q, task, read_clauses(reader, x)),
        "integrated": lambda task, x: controller(head, task, read_clauses(reader, x)),
        "packed_reader": packed.scores,
    }
    for i, (task, x, y) in enumerate(quizzes):
        actions = {name: fn(task, x).argmax(-1) for name, fn in methods.items()}
        np.testing.assert_array_equal(actions["lookup"], actions["packed_reader"])
        assert (actions["integrated"] == y).mean() == scores[i]
        assert (actions["lookup"] == y).mean() == teacher[i]
    stats = {
        "reader": sum(a.nbytes for a in reader.values()),
        "neural_head": sum(a.nbytes for a in head.values()),
        "table": counts.nbytes,
        "file_neural": path.stat().st_size,
        "file_lookup": memo.stat().st_size,
        "file_packed": packed_path.stat().st_size,
    }
    print(stats, flush=True)
    timings = {}
    for batch in (1, 256):
        rows = (
            [(name, row) for name, x, _ in quizzes for row in x]
            if batch == 1
            else [(name, x) for name, x, _ in quizzes] * 8
        )
        parsed = [(name, read_clauses(reader, x)) for name, x in rows]
        for stage, functions, inputs in (
            ("head", heads, parsed),
            ("full", methods, rows),
        ):
            timing = measure(functions, inputs, batch, rounds)
            timings[f"{stage}_{batch}"] = timing
            print(
                stage,
                batch,
                {k: float(np.median(v)) for k, v in timing.items()},
                flush=True,
            )
    result = {
        "bytes": stats,
        "us_per_menu": timings,
        "numpy": np.__version__,
        "rounds": rounds,
        "agent": 64,
    }
    (out / "timing.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rounds", type=int, default=21)
    args = parser.parse_args()
    run(args.out, args.rounds)
