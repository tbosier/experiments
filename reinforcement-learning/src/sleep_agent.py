"""Run an exported agent using NumPy and Safetensors alone, with no training archive."""

import argparse
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

CONNECTIVES = ("both", "either", "exclusive", "implies")


def network(weights, x, prefix=""):
    for i in range(3):
        x = x @ weights[f"{prefix}w{i}"] + weights[f"{prefix}b{i}"]
        if i < 2:
            x = np.maximum(x, 0)
    return x[..., 0]


def bits(codes, width):
    return ((np.asarray(codes)[..., None] >> np.arange(width)) & 1).astype(np.float32)


def read_clauses(weights, options):
    """Both the score table and the learned controller need the same two bits."""
    options = np.asarray(options, dtype=int)
    if (
        options.ndim < 2
        or options.shape[-1] != 4
        or (options < 0).any()
        or (options[..., ::2] >= 6).any()
        or (options[..., 1::2] >= 4096).any()
    ):
        raise ValueError(
            "Use rows of (rule 0..5, code 0..4095, rule 0..5, code 0..4095)"
        )
    clauses = []
    for j, offset in enumerate((96, 115)):
        x = np.zeros((*options.shape[:-1], 144), np.float32)
        x[..., offset : offset + 12] = bits(options[..., 2 * j + 1], 12) - 0.5
        x[..., offset + 12 : offset + 19] = (
            np.eye(7, dtype=np.float32)[options[..., 2 * j]] * 1.5
        )
        clauses.append(network(weights, x, "reader.") > 0.5)
    return tuple(clauses)


def controller(weights, task, clauses):
    features = np.zeros((*clauses[0].shape, 6), np.float32)
    features[..., 2 + CONNECTIVES.index(task)] = 1
    for j, observed in enumerate(clauses):
        features[..., j] = np.where(observed, 1, -1)
    return network(weights, features, "controller.")


def logic(weights, task, options):
    """Each row specifies two (predicate ID, 12-bit input) pairs."""
    return controller(weights, task, read_clauses(weights, options))


def warehouse(weights, pattern, location=None):
    """Returns the action without memory and the action with exact recall."""
    if not 0 <= pattern < 256:
        raise ValueError("Use an 8-bit pattern as an integer 0..255")
    prior = bool((network(weights, 2 * bits([pattern], 8) - 1) > 0)[0])
    hits = (
        np.flatnonzero(weights["locations"] == location) if location is not None else []
    )
    return prior, bool(weights["actions"][hits[0]]) if len(hits) else prior


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parent.parent / "sleep"
    )
    commands = p.add_subparsers(dest="agent", required=True)
    facts = commands.add_parser("logic")
    facts.add_argument("task", choices=CONNECTIVES)
    facts.add_argument("options", nargs="+", type=int)
    sites = commands.add_parser("warehouse")
    sites.add_argument("pattern", type=int)
    sites.add_argument("--location", type=int)
    cfg = p.parse_args()
    model = load_file(str(cfg.root / f"{cfg.agent}_agent.safetensors"))
    if cfg.agent == "logic":
        if len(cfg.options) % 4:
            facts.error("Each option needs two pairs of rule ID and code")
        q = logic(model, cfg.task, np.reshape(cfg.options, (-1, 4)))
        print("Network scores", q.round(5), "| selected option", q.argmax() + 1)
    else:
        actions = ("go", "pause")
        base, final = warehouse(model, cfg.pattern, cfg.location)
        print("Network", actions[base], "| final action", actions[final])
