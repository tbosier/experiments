"""Factorial comparison of logic practice, continuing from the archived B agents."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from learner import Learner, World, concatenate, evaluate, greedy_score, sync
from rules import (
    FEATURES,
    FIRST,
    FULL,
    PAIRS,
    RULES,
    SECOND,
    SINGLES,
    SYMBOLS,
    Menus,
    label,
)
from tasks import DIM, generate

BASE = Path(__file__).resolve().parent.parent
ARCHIVE = BASE / "mazes" / "skills" / "B" / "plain_logic.safetensors"
ARM_COUNT = PAIRS + 1
PROBES = (0, 8, 32, 128, 384)
PERSIST = (0, *SINGLES, FULL, SYMBOLS, PAIRS)


def expand(parent, seeds):
    """New sensors add rows to the input layer. Old inputs leave those rows silent."""
    old = parent["w0"]
    extra = torch.stack(
        [
            torch.randn(
                FEATURES - DIM,
                old.size(-1),
                generator=torch.Generator().manual_seed(51603 + s),
            )
            for s in seeds
        ]
    ).to(old.device)
    return {**parent, "w0": torch.cat([old, extra * 0.1], dim=1)}


def get_prior(seeds, device, archive=ARCHIVE):
    bank = load_file(archive)
    parent = {k: t[list(seeds)].to(device) for k, t in bank.items()}
    return expand(parent, seeds)


def slice_arms(state, ids, n):
    return {
        key: t.view(-1, n, *t.shape[1:])[list(ids)].flatten(0, 1).contiguous()
        for key, t in state.items()
    }


def random_actions(source, batch, arms):
    return source.rand(8, batch).repeat(arms, 1)


def update(net, features, answer, draws):
    q = evaluate(net.params, features).view(len(draws), -1, 4)
    with torch.no_grad():
        act = torch.where(draws < 4, draws, q.argmax(2))
        reward = (act == answer).float()
    net.update(q.gather(2, act[..., None]).squeeze(2), reward)


def practice(prior, cfg, device, offset):
    n = cfg.block
    source = Menus("practice", n, device, cfg.rng + offset)
    masks = torch.arange(1, ARM_COUNT, device=device)
    net = Learner(concatenate(*([prior] * len(masks))), cfg.lr)
    for step in range(1, cfg.updates + 1):
        x, answer, _ = source.draw(masks, cfg.batch)
        update(
            net,
            x,
            answer.repeat(len(masks), 1),
            random_actions(source, cfg.batch, len(masks)),
        )
        if step == cfg.updates // len(SINGLES):
            short = slice_arms(net.snapshot(), [m - 1 for m in SINGLES], n)
    return concatenate(prior, net.snapshot()), short


@torch.no_grad()
def rates(state, x, y, n, separate=False):
    """Every arm answers the identical unseen questions for a given seed."""
    k = len(state["w0"]) // n

    def scores(inp):
        return evaluate(state, inp.repeat(k, 1, 1)).reshape(k, n, -1, 4)

    if separate:
        a, b = x.clone(), x.clone()
        a[..., SECOND] = 0
        b[..., FIRST] = 0
        q = scores(a) + scores(b)
    else:
        q = scores(x)
    return (q.argmax(-1) == y).float().mean(2)


@torch.no_grad()
def prior_retention(state, seeds, device):
    world = World([generate(s, 2) for s in seeds], device)
    x, edges, goals = world.groups(len(state["w0"]) // len(seeds))
    x = torch.nn.functional.pad(x, (0, FEATURES - DIM))
    return greedy_score(evaluate(state, x), edges, goals).view(-1, len(seeds))


def assess_and_adapt(state, cfg, device, offset, split):
    n = cfg.block
    test = Menus(split, n, device, cfg.rng + 10000 + offset)
    singles = []
    for rule in range(len(RULES)):
        x, y, _ = test.draw(
            torch.tensor([FULL], device=device), cfg.test_batch, fixed=rule
        )
        singles.append(rates(state, x, y, n))
    pair = torch.tensor([PAIRS], device=device)
    quizzes = [test.draw(pair, cfg.test_batch)[:2] for _ in range(cfg.test_batches)]

    def score(weights, separate=False):
        return torch.stack(
            [rates(weights, x, y, n, separate) for x, y in quizzes]
        ).mean(0)

    zero = score(state)
    split_score = score(state, True)
    # Target adaptation gets disjoint raw codes and an independent stream.
    train = Menus("adapt", n, device, cfg.rng + 20000 + offset)
    net = Learner(state, cfg.lr)
    curve = [zero]
    for update_id in range(1, PROBES[-1] + 1):
        x, y, _ = train.draw(pair, cfg.batch)
        update(
            net,
            x.repeat(ARM_COUNT, 1, 1),
            y.repeat(ARM_COUNT, 1),
            random_actions(train, cfg.batch, ARM_COUNT),
        )
        if update_id in PROBES:
            curve.append(score(net.params))
    return {
        "single": torch.stack(singles, dim=2),
        "composed": split_score,
        "pair": torch.stack(curve, dim=2),
    }


def run(cfg):
    device = torch.device(cfg.device)
    if device.type == "cpu":
        torch.set_num_threads(4)
    cfg.out.mkdir(parents=True)
    begin = sync(device)
    raw = []
    models = []
    short = []
    for first in range(0, cfg.seeds, cfg.block):
        seeds = range(first, first + cfg.block)
        split = "discovery" if first < cfg.seeds // 2 else "confirmation"
        t0 = sync(device)
        prior = get_prior(seeds, device, cfg.archive)
        state, partial = practice(prior, cfg, device, first)
        t1 = sync(device)
        before = prior_retention(state, seeds, device)
        scores = assess_and_adapt(state, cfg, device, first, split)
        raw.append(
            {k: v.cpu().numpy() for k, v in {**scores, "retention": before}.items()}
        )
        models.append(
            {
                k: t.view(ARM_COUNT, cfg.block, *t.shape[1:]).cpu()
                for k, t in state.items()
            }
        )
        short.append(
            {
                k: t.view(len(SINGLES), cfg.block, *t.shape[1:]).cpu()
                for k, t in partial.items()
            }
        )
        print(
            f"{split} {first:3}..{seeds[-1]} | practice {t1 - t0:.1f}s | total {sync(device) - t0:.1f}s "
            f"| all single {raw[-1]['single'][FULL].mean(0).round(3)} "
            f"| all pair {raw[-1]['pair'][FULL].mean(0).round(3)}",
            flush=True,
        )
        del state, partial, scores
    data = {key: np.concatenate([part[key] for part in raw], axis=1) for key in raw[0]}
    for val in data.values():
        if not np.isfinite(val).all():
            raise ValueError("Nonfinite scores")
    # Selection strictly on the first half and its own holdout vocabulary.
    discovery = data["pair"][:, : cfg.seeds // 2, 0].mean(1)
    single = int(SINGLES[np.argmax(discovery[list(SINGLES)])])
    best_by_size = [
        max(
            (m for m in range(1, FULL + 1) if m.bit_count() == size),
            key=discovery.__getitem__,
        )
        for size in range(1, 7)
    ]
    best = max(best_by_size[1:], key=discovery.__getitem__)
    kept = sorted(set(PERSIST) | set(best_by_size))
    meta = {
        "archive": str(cfg.archive),
        "seeds": cfg.seeds,
        "block": cfg.block,
        "updates": cfg.updates,
        "batch": cfg.batch,
        "lr": cfg.lr,
        "rng": cfg.rng,
        "probes": [u * cfg.batch for u in PROBES],
        "test_menus": cfg.test_batch * cfg.test_batches,
        "single_menus": cfg.test_batch,
        "names": [label(m) for m in range(ARM_COUNT)],
        "retained": kept,
        "best_single": single,
        "best_combo": best,
        "best_by_size": best_by_size,
        "command": sys.argv,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
    }
    for name, parts, index in (
        ("curricula", models, kept),
        ("short", short, list(range(6))),
    ):
        stored = {
            key: torch.cat([part[key][index] for part in parts], dim=1).contiguous()
            for key in parts[0]
        }
        save_file(stored, cfg.out / f"{name}.safetensors")
        read = load_file(cfg.out / f"{name}.safetensors")
        assert all(torch.equal(read[key], val) for key, val in stored.items())
    if device.type == "cuda":
        meta["peak_bytes"] = torch.cuda.max_memory_allocated()
    np.savez_compressed(cfg.out / "scores.npz", **data)
    meta["seconds"] = sync(device) - begin
    (cfg.out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Discovery chose {label(single)} and {label(best)} | {meta['seconds']:.2f}s")
    for m in kept:
        print(
            f"{label(m):38} dev {discovery[m]:.3f} | confirm {data['pair'][m, cfg.seeds // 2 :].mean(0).round(3)} "
            f"| split {data['composed'][m, cfg.seeds // 2 :].mean():.3f}"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--seeds", type=int, default=128)
    p.add_argument("--block", type=int, default=32)
    p.add_argument("--rng", type=int, default=66224)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--updates", type=int, default=2400)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--test-batch", type=int, default=128)
    p.add_argument("--test-batches", type=int, default=4)
    cfg = p.parse_args()
    if (
        not 0 < cfg.seeds <= 128
        or cfg.block < 1
        or cfg.seeds % (2 * cfg.block)
        or cfg.updates < 6
        or cfg.updates % 6
    ):
        p.error(
            "seeds must fit two equal cohorts in whole blocks and updates must be divisible by six"
        )
    run(cfg)
