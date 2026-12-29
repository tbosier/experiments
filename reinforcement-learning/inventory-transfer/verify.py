"""Restore saved policies on CUDA, replay both studies and audit inventory balances."""

import argparse
from pathlib import Path

import design as d
import jax
import jax.numpy as j
import market as m
import measure as a
import numpy as np
import reference
from flax import serialization
from jax import random as r
from safetensors.numpy import load_file

import learner as l


def verify_state(path, weights, steps):
    expected = (weights, l.OPT.init(weights))
    params, adam = serialization.from_bytes(expected, path.read_bytes())
    assert int(adam[1][0].count) == steps
    for k, v in weights.items():
        np.testing.assert_array_equal(params[k], v)


@jax.jit
def balance(p, b):
    def one(w):
        net = w.net
        targets = l.levels(p, net)

        def daily(s, x):
            day, orders, lag = x
            nxt, row = m.move(net, s, targets[day % 7], orders, lag, day)
            old = s[0].sum() + s[1].sum()
            stock = nxt[0].sum() + nxt[1].sum()
            err = abs(stock - (old + row[8] - row[9])) / j.maximum(stock, 1.0)
            return nxt, j.stack(
                [
                    err,
                    abs(row[0] - row[1] - row[9]) / row[0],
                    -nxt[0].min(),
                    -nxt[1].min(),
                    row[1] + row[2] - row[0],
                ]
            )

        _, logs = jax.lax.scan(daily, m.start(net), (j.arange(d.EVAL), w.demand, w.lag))
        return logs.max(0)

    return jax.vmap(one)(b).max(0)


def investigate(root, create):
    rules = a.read(root / "rules.json")
    assert rules["sha"] == a.sha(root / "rules.npz")
    with np.load(root / "rules.npz") as data:
        grid, panels = data["grid"], data["panels"]
        np.testing.assert_array_equal(grid, reference.grid())
        assert a.choose(grid, panels) == rules["chosen"]
        limit = a.pooled(panels[rules["chosen"]["standard"]])["cost"]
    val = l.cases(r.PRNGKey(d.V_KEY), d.TARGET, d.VALID)
    test = l.cases(r.PRNGKey(d.T_KEY), d.TARGET, d.TEST)
    extra = l.cases(r.PRNGKey(a.FRESH), d.TARGET, d.TEST)
    ret = {
        s: l.cases(r.PRNGKey(d.RET_KEY + s), s, d.VALID) for s in (d.SMALL, d.SINGLE)
    }
    found = {}
    hits = []
    for i, z in enumerate(grid):
        rows = np.asarray(l.reference(z, val))
        check = rows.reshape(2, -1, len(d.METRICS)).sum(1, dtype=np.float64)
        np.testing.assert_array_equal(check, panels[i])
        hits.append(a.covered(rows).sum())
    found["grid"] = np.asarray(hits)
    with np.load(root / "rules.npz") as data:
        for name, k in rules["chosen"].items():
            np.testing.assert_array_equal(l.reference(grid[k], test), data[name])
            picks = a.coverage_choice(
                panels,
                found["grid"],
                limit,
                grid[:, 3] == 0 if name == "standard" else None,
            )
            found[name] = np.stack(
                [np.asarray(l.reference(grid[i], extra)) for i in picks]
            )
            print(name, picks, flush=True)
    for seed in d.SEEDS:
        base = l.init(seed)
        for arm, size in d.ARM.items():
            folder = root / str(seed) / arm
            info = a.read(folder / "record.json")
            model = load_file(folder / "path.safetensors")
            for k, h in info["files"].items():
                assert a.sha(folder / k) == h
            params = [
                {k: v[i] for k, v in model.items()} for i in range(1 + d.CAP // d.BLOCK)
            ]
            verify_state(folder / "end.msgpack", params[-1], d.CAP)
            if size:
                verify_state(folder / "lesson.msgpack", params[0], d.PRIOR)
            else:
                for k in base:
                    np.testing.assert_array_equal(base[k], params[0][k])
            with np.load(folder / "raw.npz") as raw:
                curve = raw["validation"]
                scores = []
                assert a.stopping(curve, limit) == info["stopping"]
                for i, p in enumerate(params):
                    rows = np.asarray(l.evaluate(p, val))
                    check = rows.reshape(2, -1, len(d.METRICS)).sum(1, dtype=np.float64)
                    np.testing.assert_array_equal(check, curve[i])
                    scores.append(a.covered(rows).sum())
                    if "test_" + str(i) in raw.files:
                        np.testing.assert_array_equal(
                            l.evaluate(p, test), raw["test_" + str(i)]
                        )
                for n, b in ret.items():
                    for tag in ("zero", "end"):
                        np.testing.assert_array_equal(
                            l.evaluate(params[info["selected"][tag]], b),
                            raw[f"old_{n}_{tag}"],
                        )
                if seed == d.SEEDS[0]:
                    worst = np.asarray(balance(params[-1], test))
                    print(arm, "balance", worst, flush=True)
                    assert (worst < np.array([2e-6, 2e-6, 0.002, 0.002, 0.002])).all()
                prefix = f"{seed}_{arm}"
                hits = np.array(scores)
                found[prefix + "_hits"] = hits
                picks = a.coverage_choice(curve, hits, limit)
                assert min(picks) >= 0
                found[prefix] = np.stack(
                    [np.asarray(l.evaluate(params[i], extra)) for i in picks]
                )
        print("verified", seed, flush=True)
    path = root / "coverage.npz"
    if create:
        if path.exists():
            raise FileExistsError(path)
        np.savez_compressed(path, **found)
    else:
        with np.load(path) as saved:
            assert set(saved.files) == set(found)
            for k, v in found.items():
                np.testing.assert_array_equal(v, saved[k])
    print("Verified all checkpoints on", jax.devices()[0].device_kind)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("results"))
    cli.add_argument("--create", action="store_true")
    args = cli.parse_args()
    investigate(args.root, args.create)
