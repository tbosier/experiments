"""Reload neural policies on CPU, verify the two experiments and vary exact storage."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file as load_numpy
from safetensors.torch import load_file, save_file

from compose import bundle
from learner import evaluate
from sleep_agent import CONNECTIVES, logic, warehouse
from sleep_logic import load_reader, questions
from sleep_policy import forecast, select
from sleep_world import COST, INPUTS, generate, summarize


@torch.no_grad()
def verify_logic(root, out):
    # Load only network weights and the test specification. This function
    # can run with the original reward and Boolean tables both removed.
    meta = json.loads((root / "run.json").read_text())
    n = meta["seeds"]
    data = dict(np.load(out / "logic.npz"))
    reader = load_reader(root)
    ids, labels = questions(reader, int(data["seed"]) + 3)
    heads = load_file(out / "consolidated.safetensors")
    # Send every option through the network, even when two inputs are
    # identical. No table of the controller's 16 outputs is necessary.
    features = torch.cat(
        [
            (((ids[..., None] >> torch.tensor([1, 0])) & 1) * 2 - 1).float(),
            torch.nn.functional.one_hot(ids // 4, 4).float(),
        ],
        dim=-1,
    )
    for j, method in enumerate(data["methods"]):
        head = {k: v[j * n : (j + 1) * n] for k, v in heads.items()}
        q = evaluate(head, features.flatten(1, 3)).view_as(ids)
        acc = (q.argmax(3) == labels).float().mean(2)
        np.testing.assert_array_equal(acc.numpy(), data["accuracy"][-1, j])
        if method == "balanced":
            model = {
                f"{name}.{key}": v[n // 2].contiguous()
                for name, net in (("reader", reader), ("controller", head))
                for key, v in net.items()
            }
            save_file(model, out / "logic_agent.safetensors")
            portable = load_numpy(str(out / "logic_agent.safetensors"))
            for task, name in enumerate(CONNECTIVES):
                rng = np.random.default_rng([n // 2, task, int(data["seed"]) + 3])
                tags, codes, y = bundle(rng, np.array([task]), 256, "confirmation")
                options = np.empty((256, 4, 4), dtype=int)
                options[:, :, ::2] = tags[0, :, None, :]
                options[:, :, 1::2] = codes[0]
                choice = logic(portable, name, options).argmax(1)
                np.testing.assert_array_equal(choice, q[n // 2, task].argmax(1).numpy())
                np.testing.assert_equal(
                    (choice == y[0]).mean(), float(acc[n // 2, task])
                )
    print(
        f"Verified {labels.numel():,} complete menus per replay method on CPU without reward memory.",
        flush=True,
    )


def score(records, brain, cache):
    actual = np.where(cache != 0, cache > 0, brain)
    clear, ordinary, urgent = records.transpose(2, 0, 1)
    cost = np.where(actual, clear, ordinary + COST * urgent).sum(1)
    return cost * 1000 / records.sum((1, 2))


@torch.no_grad()
def verify_warehouse(out):
    meta = json.loads((out / "warehouse.json").read_text())
    n, cap = meta["seeds"], meta["capacity"]
    data = dict(np.load(out / "warehouse.npz"))
    logs, truth = generate(n, meta["seed"])
    row = np.arange(n)[:, None]
    adaptive = meta["methods"].index("adaptive")
    j = meta["replay"].index("forecast")
    agent = {
        k: v[j * n : (j + 1) * n]
        for k, v in load_file(out / "warehouse.safetensors").items()
    }
    neural = evaluate(agent, torch.from_numpy(INPUTS).expand(n, -1, -1)) > 0
    np.testing.assert_array_equal(neural.numpy(), data["decisions"][-1])
    recall = load_file(out / "recall.safetensors")
    budgets = sorted({1, 2, 4, 8, 12, 16, 24, 32, 64, 128, cap})
    cache = {k: np.zeros(logs.pattern.shape, np.float32) for k in budgets}
    errors = []
    counts = []
    special = []
    for day, decisions in enumerate(data["decisions"]):
        brain = decisions[row, logs.pattern]
        observed, future = logs.visits[day : day + 2]
        site_values = forecast(recall, summarize(logs.pattern, observed)[2])
        costs = []
        selected = []
        retained = []
        for k in budgets:
            current = select("forecast", observed, site_values, brain, cache[k], k)
            cache[k] = current
            hits = current != 0
            costs.append(score(future, brain, current))
            selected.append(hits.sum(1))
            retained.append((truth.local & hits).sum(1))
            if k == cap:
                archived = np.zeros_like(current)
                keys, values = data["exceptions"][day].transpose(2, 0, 1)
                archived[row, keys.astype(int)] = values
                np.testing.assert_array_equal(np.sign(current), np.sign(archived))
                np.testing.assert_allclose(
                    costs[-1], data["cost"][day, adaptive], rtol=1e-6
                )
                np.testing.assert_allclose(
                    score(future, brain, np.zeros_like(current)),
                    data["net_cost"][day, adaptive],
                    rtol=1e-6,
                )
                np.testing.assert_array_equal(selected[-1], data["kept"][day, adaptive])
                np.testing.assert_array_equal(
                    retained[-1], data["special_kept"][day, adaptive]
                )
        errors.append(costs)
        counts.append(selected)
        special.append(retained)
    np.savez_compressed(
        out / "capacity.npz", budgets=budgets, cost=errors, kept=counts, local=special
    )
    # Export one deployable agent with only its weights and actual exceptions.
    policy = {k: v[0].contiguous() for k, v in agent.items()}
    keys = np.flatnonzero(cache[cap][0])
    policy["locations"] = torch.from_numpy(keys)
    policy["actions"] = torch.from_numpy(cache[cap][0, keys] > 0)
    save_file(policy, out / "warehouse_agent.safetensors")
    portable = load_numpy(str(out / "warehouse_agent.safetensors"))
    actions = np.array(
        [warehouse(portable, pattern, i) for i, pattern in enumerate(logs.pattern[0])]
    )
    np.testing.assert_array_equal(actions[:, 0], brain[0])
    np.testing.assert_array_equal(
        actions[:, 1], np.where(cache[cap][0] != 0, cache[cap][0] > 0, brain[0])
    )
    print("Reproduced all archived exception choices and next-day costs on CPU.")
    for i, k in enumerate(budgets):
        print(
            f"{k:3} slots | {np.mean(np.array(errors)[:, i]):6.2f} cost | "
            f"{np.mean(np.array(counts)[:, i]):5.2f} kept | {np.mean(np.array(special)[:, i]):5.2f} local"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    verify_logic(args.root, args.out)
    verify_warehouse(args.out)
