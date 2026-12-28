"""A portable logic skill. Inference needs NumPy and the 6,208-byte policy file."""

import argparse
from pathlib import Path

import numpy as np

CONNECTIVES = ("both", "either", "exclusive", "implies")
READER_BYTES = 6144


def values(memory):
    successes, counts = memory[..., 0], memory[..., 1]
    return np.divide(
        successes, counts, out=np.full(counts.shape, 0.5), where=counts > 0
    )


def encode(reader, counts):
    return (
        np.packbits(reader, bitorder="little").tobytes()
        + counts.astype("<u2").tobytes()
    )


class Skill:
    def __init__(self, data):
        if len(data) != READER_BYTES + 64:
            raise ValueError("Expected 6208 bytes")
        self.bits = np.unpackbits(
            np.frombuffer(data[:READER_BYTES], np.uint8), bitorder="little"
        ).reshape(2, 6, 4096)
        self.q = values(np.frombuffer(data[READER_BYTES:], "<u2").reshape(4, 4, 2))

    def scores(self, task, options):
        """Score (..., 4) arrays of (rule, input, rule, input)."""
        options = np.asarray(options, dtype=int)
        if (
            options.shape[-1] != 4
            or np.any(options < 0)
            or np.any(options[..., ::2] >= 6)
            or np.any(options[..., 1::2] >= 4096)
        ):
            raise ValueError("Expected rule IDs 0..5 and codes 0..4095")
        a, x, b, y = np.moveaxis(options, -1, 0)
        pair = 2 * self.bits[0, a, x] + self.bits[1, b, y]
        return self.q[CONNECTIVES.index(task), pair]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("task", choices=CONNECTIVES)
    p.add_argument("options", nargs="+", type=int)
    args = p.parse_args()
    if len(args.options) % 4:
        p.error("Each option needs a rule, code, rule, code")
    result = Skill(args.path.read_bytes()).scores(
        args.task, np.reshape(args.options, (-1, 4))
    )
    print(
        "Predicted rewards",
        result.round(4),
        "| choose option",
        int(result.argmax() + 1),
    )
