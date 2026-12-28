"""Compare one lesson at a time with interleaving, with and without prior memories."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from curriculum import BASE, prior_retention, random_actions, rates
from learner import Learner, World, concatenate, evaluate, sync
from recall import Library
from rules import FEATURES, FIRST, FULL, PAIRS, SECOND, Menus
from tasks import CELLS, DIM, generate

METHODS = ("blocks", "blocks_old_rules", "blocks_both", "mixed_maze", "mixed")
K = len(METHODS)


def replay_previous(net, experience, rewards, steps, rng):
    """Only the two replay arms see old selected options and their original rewards."""
    n = experience.shape[1]
    ids = torch.randint(steps, (n, 16), generator=rng, device=experience.device)
    prior = torch.zeros(2, n, 16, FEATURES, device=experience.device)
    saved = experience.gather(
        2, ids[None, :, :, None].expand(2, -1, -1, experience.shape[-1])
    )
    prior[..., FIRST.start : SECOND.stop] = saved.float() * 0.5
    reward = rewards.gather(2, ids[None].expand(2, -1, -1))
    params = {key: val[n : 3 * n] for key, val in net.params.items()}
    estimate = evaluate(params, prior.flatten(0, 1))
    return (estimate.view(2, n, -1) - reward.float()).square().mean(2).sum()


def remember_map(net, x, table, rng):
    """Enforce a margin around four old actions. No new maze rewards or rollouts."""
    n = len(x)
    pos = torch.randint(CELLS - 1, (n, 4), generator=rng, device=x.device)
    row = torch.arange(n, device=x.device)[:, None]
    obs = x[row, pos].reshape(n, 16, FEATURES)
    targets = table[row, pos]
    params = {key: val[2 * n : 4 * n] for key, val in net.params.items()}
    q = evaluate(params, obs.repeat(2, 1, 1)).view(2, n, 4, 4)
    best = q.gather(3, targets[None, :, :, None].expand(2, -1, -1, -1))
    alternative = torch.arange(4, device=x.device) != targets[:, :, None]
    return ((0.1 + q - best).relu().square() * alternative).mean((2, 3)).sum()


def old_examples(seeds, library, device):
    w = World([generate(s, 2) for s in seeds], device)
    x, _, goals = w.groups(1)
    x = torch.nn.functional.pad(x, (0, FEATURES - DIM)).view(
        len(seeds), CELLS, 4, FEATURES
    )
    keep = torch.arange(CELLS, device=device)[None, :] != goals
    actions = torch.as_tensor(
        library.table("B", "plain_logic")[list(seeds)], device=device
    )
    return x[keep].view(len(seeds), -1, 4, FEATURES), actions[keep].view(len(seeds), -1)


def study(prior, cfg, seeds, library, device):
    n = len(seeds)
    first = seeds[0]
    train = Menus("practice", n, device, cfg.rng + first)
    split = "discovery" if first < cfg.seeds // 2 else "confirmation"
    test = Menus(split, n, device, cfg.rng + 10000 + first)
    tests = [
        test.draw(torch.tensor([FULL], device=device), cfg.single_menus, fixed=i)[:2]
        for i in range(6)
    ]
    pairs = [
        test.draw(torch.tensor([PAIRS], device=device), cfg.single_menus)[:2]
        for _ in range(cfg.test_menus // cfg.single_menus)
    ]
    x, table = old_examples(seeds, library, device)
    orders = np.stack(
        [np.random.default_rng([s, 819306]).permutation(6) for s in seeds]
    )
    order = torch.as_tensor(orders, device=device)
    rng = torch.Generator(device=device).manual_seed(cfg.rng + first + 30000)
    width = SECOND.stop - FIRST.start
    count = cfg.batch * cfg.updates
    experience = torch.empty(2, n, count, width, dtype=torch.int8, device=device)
    rewards = torch.empty(2, n, count, dtype=torch.bool, device=device)
    masks = torch.full((K,), FULL, device=device, dtype=torch.long)
    net = Learner(concatenate(*([prior] * K)), cfg.lr)
    span = cfg.updates // 6
    before = []
    quiz = []
    for step in range(cfg.updates + 1):
        if step % span == 0:
            before.append(prior_retention(net.params, seeds, device))
            quiz.append(torch.stack([rates(net.params, a, b, n) for a, b in tests], 2))
        if step == cfg.updates:
            break
        # Same order and choice draws across the three blocked variants. The
        # optimizer and the network both continue across all six lesson changes.
        block = step // span
        tags = order[:, block][None, :, None].expand(3, n, 1)
        features, answer, _ = train.draw(masks, cfg.batch, ordered=tags)
        draws = random_actions(train, cfg.batch, K)
        q = evaluate(net.params, features).view(K * n, cfg.batch, 4)
        with torch.no_grad():
            chosen = torch.where(draws < 4, draws, q.argmax(2))
            reward = chosen == answer.repeat(K, 1)
            observed = features[n : 3 * n].view(2 * n, cfg.batch, 4, FEATURES)
            selected = observed.gather(
                2, chosen[n : 3 * n, :, None, None].expand(-1, -1, 1, FEATURES)
            ).squeeze(2)
            pos = slice(step * cfg.batch, (step + 1) * cfg.batch)
            experience[:, :, pos] = 2 * selected[..., FIRST.start : SECOND.stop].view(
                2, n, cfg.batch, width
            )
            rewards[:, :, pos] = reward[n : 3 * n].view(2, n, cfg.batch)
        pred = q.gather(2, chosen[..., None]).squeeze(2)
        loss = (pred - reward.float()).square().mean(1).sum()
        if block:
            loss = loss + 0.5 * replay_previous(
                net, experience, rewards, block * span * cfg.batch, rng
            )
        loss = loss + 2 * remember_map(net, x, table, rng)
        net.opt.zero_grad(set_to_none=True)
        loss.backward()
        net.opt.step()

    def score(separate):
        return torch.stack(
            [rates(net.params, a, b, n, separate) for a, b in pairs]
        ).mean(0)

    data = {
        "maze": torch.stack(before, 2),
        "single": torch.stack(quiz, 2),
        "pair": score(False),
        "composed": score(True),
    }
    result = {key: t.cpu().numpy() for key, t in data.items()}
    result["order"] = orders
    return result, {
        key: v.reshape(K, n, *v.shape[1:]).cpu() for key, v in net.snapshot().items()
    }


def main(args):
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(4)
    start = sync(device)
    cfg = SimpleNamespace(**json.loads((args.root / "run.json").read_text()))
    output = args.out or args.root / "rehearsal"
    output.mkdir(parents=True)
    library = Library(args.library)
    model = load_file(args.root / "curricula.safetensors")
    results = []
    banks = []
    for first in range(0, cfg.seeds, cfg.block):
        seeds = range(first, first + cfg.block)
        prior = {
            k: t[cfg.retained.index(0), first : first + cfg.block].to(device)
            for k, t in model.items()
        }
        scores, state = study(prior, cfg, seeds, library, device)
        results.append(scores)
        banks.append(state)
        print(
            f"Through seed {seeds[-1]} | B {scores['maze'][:, :, -1].mean(1).round(3)} | "
            f"singles {scores['single'][:, :, -1].mean((1, 2)).round(3)}",
            flush=True,
        )
    data = {
        key: np.concatenate(
            [row[key] for row in results], axis=0 if key == "order" else 1
        )
        for key in results[0]
    }
    out = {k: torch.cat([s[k] for s in banks], dim=1) for k in model}
    save_file(out, output / "policies.safetensors")
    check = load_file(output / "policies.safetensors")
    for key, t in out.items():
        assert torch.equal(t, check[key])
    np.savez_compressed(output / "stats.npz", **data)
    meta = {"methods": METHODS, "seconds": sync(device) - start}
    (output / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Confirmation direct", data["pair"][:, cfg.seeds // 2 :].mean(1).round(4))
    print("Confirmation split", data["composed"][:, cfg.seeds // 2 :].mean(1).round(4))
    print(f"Finished in {meta['seconds']:.2f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--library", type=Path, default=BASE / "mazes")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--out", type=Path)
    main(p.parse_args())
