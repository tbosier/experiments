"""Second sleep cycle. Show the LLM 16 paired readings from a changed sensor board."""

import argparse
import json
from pathlib import Path

import numpy as np

from sleep_compiler import parse
from sleep_propose import DEV_SEED, GRAMMAR, PREAMBLE, ask, text_bits
from sleep_world import generate

SCHEMA = {
    "type": "object",
    "properties": {"source": {"type": "string"}, "summary": {"type": "string"}},
    "required": ["source", "summary"],
    "additionalProperties": False,
}
INPUTS = "x0,x1,x2,x3,x4,x5,x6,x7"


def changed(x):
    return x ^ (x >> 1)


def calibration():
    logs, _ = generate(1, DEV_SEED)
    present = logs.visits[0, 0].sum(1) > 0
    observed = np.unique(logs.pattern[0, present])
    shuffled = np.random.default_rng(1592).permutation(observed)
    return shuffled[:16], shuffled[16:]


def prompt(library):
    samples, _ = calibration()
    pairs = [[text_bits(changed(k)), text_bits(k)] for k in samples]
    return (
        PREAMBLE
        + "\n"
        + """
Our previous skill library worked across warehouses. A new sensor board changes the readings, and reordering or flipping individual sensors failed validation. Preserve the working library. Recover the old reading bits from new ones so we can reuse the skills. Output only new Boolean function definitions in source and a short summary. No warehouse action labels are available. Infer the simplest plausible general transformation, avoiding a lookup table.
"""
        + "The "
        + GRAMMAR
        + "\n\n"
        + f"""
The previous library below is already defined. You may reuse its functions. Do not repeat their definitions.
{library}
Define functions d0({INPUTS}) to d7({INPUTS}) inclusive in any dependency order. Each takes ALL 8 new bits in order and predicts the corresponding single old bit. The LEFTMOST digit is bit ZERO in both strings. These are 16 paired observations in [NEW, OLD] order:
{json.dumps(pairs)}
"""
    )


def decoder(source):
    library = parse(source)
    keys = [f"d{i}" for i in range(8)]
    if any(k not in library or len(library[k].arguments) != 8 for k in keys):
        raise ValueError("Missing decoder output or wrong arity")
    return sum(library[k].outputs.astype(int) << i for i, k in enumerate(keys))


def verify(source):
    old = decoder(source)
    train, valid = calibration()
    if (
        len(np.unique(old)) != 256
        or not np.array_equal(old[changed(train)], train)
        or not np.array_equal(old[changed(valid)], valid)
    ):
        raise ValueError("Refusing an ambiguous or inconsistent sensor adapter")
    return old


def repaired(name):
    args = ",".join(f"d{i}({INPUTS})" for i in range(8))
    return f"repaired{name}({INPUTS}) = {name}({args})"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--ask", action="store_true")
    cfg = p.parse_args()
    library = json.loads((cfg.out / "astra.json").read_text())["proposal"]["source"]
    text = prompt(library)
    path = cfg.out / "calibration.txt"
    if path.exists() and path.read_text() != text:
        raise ValueError("Calibration prompt changed, choose a new directory")
    path.write_text(text)
    if cfg.ask:
        ask(text, SCHEMA, cfg.out / "adapter.json")
