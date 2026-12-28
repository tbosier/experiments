"""Distill the previous agents' learned payoff memories into their last neural controller."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from compose import bundle
from learner import Learner, concatenate, evaluate, sync
from rules import CLAUSES, FEATURES, FIRST, FULL, SECOND, label
from skill import CONNECTIVES, values

METHODS = ("frequency", "balanced", "error")
CHECKS = (0, 4, 16, 64, 128, 256)


def inputs(device):
    # All possible values of the two binary neural outputs and the task cue.
    ids = torch.arange(16, device=device)
    bits = torch.stack([(ids >> 1) & 1, ids & 1], dim=-1).float()
    return torch.cat([2 * bits - 1, torch.eye(4, device=device)[ids // 4]], 1)


def load_reader(root, device="cpu"):
    compact = root / "sleep-inputs.safetensors"
    if compact.exists():
        return {
            key[7:]: v.to(device)
            for key, v in load_file(compact).items()
            if key.startswith("reader.")
        }
    meta = json.loads((root / "run.json").read_text())
    bank = load_file(root / "curricula.safetensors")
    return {k: v[meta["retained"].index(FULL)].to(device) for k, v in bank.items()}


def load_prior(root, device):
    with np.load(root / "composition" / "memory.npz") as archive:
        counts = archive["counts"][0]
    compact = root / "sleep-inputs.safetensors"
    if compact.exists():
        prior = {
            key[6:]: v.to(device)
            for key, v in load_file(compact).items()
            if key.startswith("prior.")
        }
        return prior, load_reader(root, device), counts
    meta = json.loads((root / "run.json").read_text())
    cfg = json.loads((root / "composition" / "run.json").read_text())
    n = meta["seeds"]
    names = [m for m in cfg["methods"] if m.startswith("head/")]
    head = names.index("head/" + label(FULL))
    pieces = []
    for offset in range(0, n, cfg["block"]):
        states = load_file(
            root / "composition" / f"controllers_{offset:03}.safetensors"
        )
        pieces.append(
            {k: v[-1, head].contiguous().to(device) for k, v in states.items()}
        )
    return concatenate(*pieces), load_reader(root, device), counts


@torch.no_grad()
def questions(reader, seed, menus=256):
    """Use only neural computation to turn two raw tagged clauses into two bits.
    This step is shared across controllers. It never reads a payoff or reader table.
    """
    n = len(reader["w0"])
    device = reader["w0"].device
    tests = []
    for task in range(4):
        encoded = []
        targets = []
        for start in range(0, n, 16):
            end = min(n, start + 16)
            batch = end - start
            subsets = []
            for i in range(start, end):
                rng = np.random.default_rng([i, task, seed])
                pool = "discovery" if i < n // 2 else "confirmation"
                subsets.append(bundle(rng, np.array([task]), menus, pool))
            tags, codes, answer = (
                np.concatenate(field) for field in zip(*subsets, strict=True)
            )
            x = np.zeros((batch, menus, 4, FEATURES), np.float32)
            network = {k: v[start:end] for k, v in reader.items()}
            outputs = []
            for j, slot in enumerate((FIRST, SECOND)):
                x.fill(0)
                x[..., slot] = CLAUSES[tags[:, :, j, None], codes[..., j]]
                q = evaluate(network, torch.as_tensor(x, device=device).flatten(1, 2))
                outputs.append((q > 0.5).long().view(batch, menus, 4))
            encoded.append(task * 4 + 2 * outputs[0] + outputs[1])
            targets.append(answer)
        tests.append(
            (
                torch.cat(encoded),
                torch.as_tensor(np.concatenate(targets), device=device),
            )
        )
    return torch.stack([x for x, _ in tests], 1), torch.stack([y for _, y in tests], 1)


def accuracy(q, queries):
    idx, answer = queries
    n = len(answer)
    copies = len(q) // n
    chosen = (
        q.gather(1, idx.flatten(1).repeat(copies, 1))
        .view(copies, n, 4, -1, 4)
        .argmax(4)
    )
    return (chosen == answer).float().mean(3).cpu().numpy()


def consolidate(prior, counts, seed):
    """Only past (successes, visits) are available for learning. No test queries."""
    device = prior["w0"].device
    n = len(prior["w0"])
    k = len(METHODS)
    teacher = torch.as_tensor(
        values(counts), dtype=torch.float32, device=device
    ).reshape(n, 16)
    freq = torch.as_tensor(counts[..., 1].astype(np.float32), device=device).view(n, 16)
    if (freq == 0).any():
        raise ValueError("Missing teacher observations")
    net = Learner(concatenate(*([prior] * k)), 0.008)
    rng = torch.Generator(device=device).manual_seed(seed)
    x = inputs(device)[None].expand(k * n, -1, -1)
    history = []
    for i in range(CHECKS[-1] + 1):
        q = evaluate(net.params, x)
        if i in CHECKS:
            history.append(q.detach().clone())
        if i == CHECKS[-1]:
            break
        with torch.no_grad():
            # Compare replaying observed visits, sweeping the compressed memory,
            # and sampling with a bias toward current disagreement.
            gap = (q[-n:] - teacher).abs() + 0.025
            probs = torch.cat((freq, gap))
            cdf = (probs / probs.sum(1, keepdim=True)).cumsum(1)
            u = torch.rand((n, 16), generator=rng, device=device)
            sample = torch.searchsorted(cdf, u.repeat(2, 1)).clamp_max(15)
            idx = torch.cat(
                [
                    sample[:n],
                    torch.arange(16, device=device)[None].expand(n, -1),
                    sample[n:],
                ]
            )
        net.update(q.gather(1, idx), teacher.repeat(k, 1).gather(1, idx))
    return net.snapshot(), torch.stack(history), teacher


def run(root, out, device, seed):
    if device.type == "cpu":
        torch.set_num_threads(4)
    out.mkdir(parents=True, exist_ok=True)
    prior, reader, counts = load_prior(root, device)
    n = len(counts)
    start = sync(device)
    final, history, teacher = consolidate(prior, counts, seed)
    elapsed = sync(device) - start
    path = out / "consolidated.safetensors"
    save_file({k: w.cpu() for k, w in final.items()}, path)
    saved = load_file(path, device=str(device))
    q = evaluate(saved, inputs(device)[None].expand(n * len(METHODS), -1, -1))
    torch.testing.assert_close(q, history[-1])
    tests = questions(reader, seed + 3)
    acc = np.stack([accuracy(h, tests) for h in history])
    ref = accuracy(teacher, tests)[0]
    # Independent diagnostic of symmetry on the two predicted bits. Implication
    # must preserve the difference between false->true and true->false.
    outputs = history.view(len(CHECKS), len(METHODS), n, 4, 4).cpu().numpy()
    pred = outputs > 0.5
    symmetric = pred[:, :, :, :3, 1] == pred[:, :, :, :3, 2]
    directed = pred[:, :, :, 3, 1] & ~pred[:, :, :, 3, 2]
    np.savez_compressed(
        out / "logic.npz",
        accuracy=acc,
        teacher=ref,
        outputs=outputs,
        methods=METHODS,
        checks=CHECKS,
        seconds=elapsed,
        symmetric=symmetric,
        directed=directed,
        relations=CONNECTIVES,
        seed=seed,
    )
    print("Fresh held-out menus, no payoff reads at evaluation")
    for i, name in enumerate(METHODS):
        print(
            name,
            acc[:, i, n // 2 :].mean((1, 2)).round(4),
            acc[-1, i, n // 2 :].mean(0).round(4),
        )
    print(
        "Prior table alone",
        ref[n // 2 :].mean(),
        "| offline seconds",
        round(elapsed, 2),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--seed", type=int, default=514803)
    args = p.parse_args()
    run(args.root, args.out, torch.device(args.device), args.seed)
