"""Compare two weights with the same allowance for exact memories before deployment."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from sleep_compiler import run_graph
from sleep_experiment import SAVED, distill, old_network, read
from sleep_policy import REPLAY, decisions, nights, tensor
from sleep_transfer import bind, cost, guarded, remember, variants, vote
from sleep_world import INPUTS, generate

REPLICATION_SEED = 7623091


def choose(pattern, recent, old, proposed, spec):
    """Deploy only if recent realized cost with matching exceptions would not rise."""
    a = remember(pattern, recent, old, spec)
    b = remember(pattern, recent, proposed, spec)
    history = recent.sum(0)
    accept = cost(pattern, history, proposed, b) <= cost(pattern, history, old, a)
    return accept, a, b


def compare(out, logs, truth, old_weights, integrated, spec):
    n = len(logs.pattern)
    x = tensor(INPUTS, torch.device("cpu"))[None].expand(n, -1, -1)
    old = decisions(old_weights, x)
    new = decisions(integrated, x)
    accept, a, b = choose(logs.pattern, logs.visits[3:6], old, new, spec)
    selection = {
        k: torch.where(torch.from_numpy(accept)[:, None, None], v, old_weights[k])
        for k, v in integrated.items()
    }
    save_file(selection, out / "protected.safetensors")
    policy = decisions(load_file(out / "protected.safetensors"), x)
    np.testing.assert_array_equal(policy, np.where(accept[:, None], new, old))
    # Freeze both candidates, the selection and the caches before scoring day 7.
    final = np.where(accept[:, None], b, a)
    clip = np.zeros((n, 8), int) - 1
    for i, ids in enumerate(final):
        active = np.flatnonzero(ids)
        clip[i, : len(active)] = active
    result = {"accepted": accept, "locations": clip}
    probe = truth.withheld & truth.warning
    for name, p, cache in [
        ("old", old, a),
        ("integrated", new, b),
        ("protected", policy, final),
    ]:
        result[name] = cost(logs.pattern, logs.visits[6], p, cache)
        result[name + "_exact"] = (p == (truth.ordinary | truth.warning)).all(1)
        result[name + "_warning"] = p[probe]
        # Separate unnecessary pauses, misses at persistent local exceptions and other misses.
        row = np.arange(n)[:, None]
        action = p[row, logs.pattern] | cache
        clear, regular, high = logs.visits[6].astype(int).transpose(2, 0, 1)
        result[name + "_extra"] = (action * clear).sum(1)
        result[name + "_local_misses"] = (~action * high * truth.local).sum(1)
        result[name + "_other_misses"] = (~action * high * ~truth.local).sum(1)
        result[name + "_routine_misses"] = (~action * regular).sum(1)
    np.savez_compressed(out / "deployment.npz", **result)
    print("Accepted", accept.sum(), "of", n, "| old, integrated, protected", flush=True)
    for name in ("old", "integrated", "protected"):
        print(
            name,
            round(result[name].mean(), 3),
            result[name + "_exact"].sum(),
            result[name + "_warning"].sum(),
            flush=True,
        )


def run(out, device, responses):
    torch.set_num_threads(4)
    start = time.monotonic()
    cfg = read(SAVED / "warehouse.json")
    n = cfg["seeds"]
    spec = read(responses / "astra.json")["proposal"]["memory"]
    logs, truth = generate(n, cfg["seed"])
    compare(
        out,
        logs,
        truth,
        old_network(cfg),
        load_file(out / "integrated.safetensors"),
        spec,
    )
    # Separate replication after observing the archive tradeoff. The original
    # two learned forecast models are frozen. The simulation seed is new.
    dest = out / "replication"
    dest.mkdir(exist_ok=True)
    logs, truth = generate(n, REPLICATION_SEED)
    models = [
        load_file(SAVED / f"{key}.safetensors", device=str(device))
        for key in ("transfer", "recall")
    ]
    _, prior = nights(
        logs, truth, models, device, REPLICATION_SEED, cfg["steps"], cfg["capacity"]
    )
    j = REPLAY.index("forecast")
    weights = {k: v[j * n : (j + 1) * n].cpu().contiguous() for k, v in prior.items()}
    save_file(weights, dest / "prior.safetensors")
    table = run_graph(read(out / "library.graph.json"), "w0", np.arange(256))
    family, _ = variants(table)
    hist = logs.visits[:3].sum(0)
    best, ties = bind(family.astype(np.float32), vote(logs.pattern, hist))
    targets = family[best]
    admit = guarded(logs.pattern, hist, logs.visits[3], targets, ties)
    updated, _, _, first = distill(weights, targets, admit, device, dest)
    print("Replication checkpoints", np.unique(first, return_counts=True), flush=True)
    compare(dest, logs, truth, weights, updated, spec)
    print(f"Finished in {time.monotonic() - start:.2f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--responses",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "compiler",
    )
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    cfg = p.parse_args()
    run(cfg.out, torch.device(cfg.device), cfg.responses)
