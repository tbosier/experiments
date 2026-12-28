"""Learn how to combine practiced predicates through rewards in four new tasks."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from learner import Learner, concatenate, evaluate, sync
from rules import (
    CLAUSES,
    CODES,
    FEATURES,
    FIRST,
    FULL,
    PAIRS,
    POOLS,
    SECOND,
    book,
    label,
)
from skill import CONNECTIVES

# Environment outcomes for FF, FT, TF, TT. This table is never a network input.
OUTCOMES = np.array(
    [[0, 0, 0, 1], [0, 1, 1, 1], [0, 1, 1, 0], [1, 1, 0, 1]], dtype=bool
)
PROBES = (0, 4, 16, 64, 128, 256)
BATCH = 16
SMALL = (6, 16, 16, 1)


def controller(seeds, device):
    gens = [torch.Generator().manual_seed(872931 + s) for s in seeds]
    result = {}
    for i, (a, b) in enumerate(itertools.pairwise(SMALL)):
        w = torch.stack([torch.randn(a, b, generator=g) for g in gens])
        result[f"w{i}"] = w.to(device) * np.sqrt((2 if b > 1 else 0.25) / a)
        result[f"b{i}"] = torch.zeros(len(seeds), 1, b, device=device)
    return result


def order_of_tasks(seeds):
    # Every consecutive quartet of agents sees all four starting contexts.
    return np.stack(
        [
            np.roll(np.random.default_rng([s // 4, 19096]).permutation(4), s % 4)
            for s in seeds
        ]
    )


def bundle(rng, context, batch, pool):
    """Uniformly draw one accepted option and three rejected ones. Pairings at
    test time have circular distance one. Practice uses distances two and three.
    """
    n = len(context)
    first = rng.integers(6, size=(n, batch))
    offsets = (2, 3, 4) if pool == "adapt" else (1, 5)
    second = (first + rng.choice(offsets, size=first.shape)) % 6
    tags = np.stack([first, second], axis=-1)
    answer = rng.integers(4, size=(n, batch))
    good = answer[:, :, None] == np.arange(4)
    index = 2 * context[:, None, None] + good
    patterns = np.stack(
        [np.resize(np.flatnonzero(t == v), 6) for t in OUTCOMES for v in (0, 1)]
    )
    status = patterns[index, rng.integers(6, size=good.shape)]
    flags = np.stack([status >= 2, status % 2 == 1], axis=-1)
    ids, sizes = book(POOLS[pool])
    group = tags[:, :, None, :] * 2 + flags
    codes = ids[group, rng.integers(sizes[group])]
    return tags, codes, answer


def experience(questions, context, tables):
    """Raw features and routed bits share the same tasks and answer positions."""
    device = tables.device
    tags, codes, answer = (torch.as_tensor(val, device=device) for val in questions)
    n, b = answer.shape
    raw = torch.zeros(n, b, 4, FEATURES, device=device)
    clause = torch.as_tensor(CLAUSES, device=device)
    for i, slot in enumerate((FIRST, SECOND)):
        raw[..., slot] = clause[tags[:, :, i, None], codes[..., i]]
    cue = torch.eye(4, device=device)[torch.as_tensor(context, device=device)]
    raw[..., -4:] = cue[:, None, None, :]
    rows = torch.arange(n, device=device)[:, None, None, None]
    pred = tables[:, rows, torch.arange(2, device=device), tags[:, :, None, :], codes]
    inputs = torch.empty(len(tables), n, b, 4, 6, device=device)
    inputs[..., :2] = pred.float() * 2 - 1
    inputs[..., 2:] = cue[:, None, None, :]
    return raw.view(n, -1, FEATURES), inputs.flatten(0, 1).flatten(1, 2), answer


@torch.no_grad()
def compile_bits(models, n, device):
    """One inference pass per slot and operator, using only the input bits."""
    k = len(models["b2"]) // n
    table = torch.empty((k, n, 2, 6, CODES), device=device, dtype=torch.bool)
    x = torch.zeros(1, CODES, FEATURES, device=device)
    for slot, where in enumerate((FIRST, SECOND)):
        x.zero_()
        for r in range(6):
            x[..., where] = torch.as_tensor(CLAUSES[r], device=device)
            table[:, :, slot, r] = (
                evaluate(models, x.expand(k * n, -1, -1)) > 0.5
            ).reshape(k, n, CODES)
    return table


@torch.no_grad()
def quiz(net, heads, x, features, answer):
    n, b = answer.shape
    direct = evaluate(net.params, x.repeat(len(net.params["b2"]) // n, 1, 1))
    routed = evaluate(heads.params, features)
    scores = torch.cat([direct, routed]).reshape(-1, n, b, 4)
    return (scores.argmax(-1) == answer).float().mean(2)


def fit(model, x, answer, draw):
    repeats = len(model.params["b2"]) // len(answer)
    q = evaluate(model.params, x).view(len(draw) * repeats, -1, 4)
    r = draw.repeat(repeats, 1)
    with torch.no_grad():
        action = torch.where(r < 4, r, q.argmax(2))
    model.update(
        q.gather(2, action[..., None]).squeeze(2),
        (action == answer.repeat(repeats, 1)).float(),
    )


def study(models, bank, seeds, output, device, split, rng_seed):
    n = len(seeds)
    rng = np.random.default_rng([rng_seed, seeds[0]])
    rng_test = np.random.default_rng([rng_seed + 1, seeds[0]])
    order = order_of_tasks(seeds)
    tables = compile_bits(models, n, device)
    np.testing.assert_array_equal(tables[-2].cpu().numpy(), bank[0])
    # Last two entries are separate specialists, one per rule with matched
    # overall practice, and a more expensive 6x bank for comparison.
    tables = torch.cat([tables, torch.as_tensor(bank[1:], device=device)])
    initial = controller(seeds, device)
    heads = Learner(concatenate(*([initial] * len(tables))), 0.003)
    net = Learner(models, 0.003)
    direct = len(models["b2"]) // n
    queries = [
        experience(bundle(rng_test, order[:, i], 256, split), order[:, i], tables)
        for i in range(4)
    ]
    history = []
    saved = []
    for i in range(4):
        context = order[:, i]
        curve = []
        for step in range(PROBES[-1] + 1):
            if step in PROBES:
                curve.append(quiz(net, heads, *queries[i]))
            if step == PROBES[-1]:
                break
            x, features, ans = experience(
                bundle(rng, context, BATCH, "adapt"), context, tables
            )
            r = torch.as_tensor(rng.integers(8, size=(n, BATCH)), device=device)
            fit(net, x.repeat(direct, 1, 1), ans, r)
            fit(heads, features, ans, r)
        history.append(torch.stack(curve, 2))
        saved.append(heads.snapshot())
    last = torch.stack([quiz(net, heads, *test) for test in queries], 2)
    policy = {
        k: torch.stack([s[k] for s in saved])
        .view(4, len(tables), n, *v.shape[1:])
        .cpu()
        for k, v in saved[0].items()
    }
    path = output / f"controllers_{seeds[0]:03}.safetensors"
    save_file(policy, path)
    restored = load_file(path, device=str(device))
    for i in range(4):
        weights = {k: v[i].flatten(0, 1) for k, v in restored.items()}
        x, features, answer = queries[i]
        q = evaluate(weights, features).view(len(tables), n, -1, 4)
        score = (q.argmax(3) == answer).float().mean(2)
        torch.testing.assert_close(score, history[i][direct:, :, -1])
    return torch.stack(history, 2).cpu().numpy(), last.cpu().numpy(), order


def main(args):
    root = args.root
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(4)
    t0 = sync(device)
    cfg = json.loads((root / "run.json").read_text())
    previous = json.loads((root / "navigation" / "run.json").read_text())
    replay = json.loads((root / "rehearsal" / "run.json").read_text())
    output = args.out or root / "composition"
    output.mkdir(parents=True)
    weights = load_file(root / "curricula.safetensors")
    extra = load_file(root / "rehearsal" / "policies.safetensors")
    bank = (
        np.unpackbits(
            np.fromfile(root / "navigation" / "readers.bin", np.uint8),
            bitorder="little",
        )
        .reshape(previous["reader_shape"])
        .astype(bool)
    )
    # Pair practice is excluded because it saw all operator pairs. The challenge
    # here is to learn on 9 unordered pairs and generalize to the 6 other pairs.
    use = [m for m in cfg["retained"] if m not in (PAIRS, FULL)]
    select = [cfg["retained"].index(m) for m in use]
    names = [label(m) for m in use] + [label(FULL), "mixed_maze"]
    methods = [f"direct/{m}" for m in names] + [
        f"head/{m}" for m in names + ["bank_equal", "bank_long"]
    ]
    rows = []
    for first in range(0, cfg["seeds"], args.block):
        seeds = range(first, first + args.block)
        selected = select + [cfg["retained"].index(FULL)]
        models = {
            k: torch.cat(
                [
                    v[selected, first : first + args.block],
                    extra[k][
                        replay["methods"].index("mixed_maze"),
                        first : first + args.block,
                    ].unsqueeze(0),
                ]
            )
            .flatten(0, 1)
            .to(device)
            for k, v in weights.items()
        }
        split = "discovery" if first < cfg["seeds"] // 2 else "confirmation"
        rows.append(
            study(
                models,
                bank[:, first : first + args.block],
                seeds,
                output,
                device,
                split,
                args.rng,
            )
        )
        print(
            f"Through {seeds[-1]} | mixed head {rows[-1][0][-4].mean((0, 1)).round(3)}",
            flush=True,
        )
    curve, last, orders = [
        np.concatenate(col, axis=axis)
        for col, axis in zip(zip(*rows, strict=True), (1, 1, 0), strict=True)
    ]
    np.savez_compressed(output / "scores.npz", curve=curve, last=last, order=orders)
    info = {
        "methods": methods,
        "block": args.block,
        "rng": args.rng,
        "probes": [p * BATCH for p in PROBES],
        "seconds": sync(device) - t0,
        "names": CONNECTIVES,
        "controller": SMALL,
    }
    (output / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    for i, method in enumerate(methods):
        print(f"{method:38} {curve[i, cfg['seeds'] // 2 :].mean((0, 1)).round(3)}")
    print(f"Finished in {info['seconds']:.1f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--block", type=int, default=32)
    p.add_argument("--rng", type=int, default=65081)
    p.add_argument("--out", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = p.parse_args()
    if json.loads((args.root / "run.json").read_text())["seeds"] % (2 * args.block):
        p.error("Choose a block size dividing both cohorts")
    main(args)
