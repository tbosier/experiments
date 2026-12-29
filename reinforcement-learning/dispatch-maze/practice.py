"""Paired starts for the four training conditions. Pilot students are separate from the reported students."""

from pathlib import Path
from time import perf_counter

import agent as a
import depot as e
import jax
import jax.numpy as j
import numpy as np
import protocol as d
import run_study
import world as w
from safetensors.numpy import load_file
from world import R


def source(seeds):
    pilot = seeds[0] == d.PILOT[0]
    root = Path("../delayed-recall")
    suffix = Path("pilot" if pilot else "main") / "notes" / str(seeds[0]) / "short"
    base = root / "results" / suffix
    meta = w.read(base / "record.json")
    file = base / "end.safetensors"
    if not file.exists() and pilot:
        file = root / "runs" / suffix / "end.safetensors"
    assert list(seeds) == meta["seeds"] and w.digest(file) == meta["files"][file.name]
    return jax.device_put(load_file(file)), meta


def rates(n, lr=0.0015):
    return [
        j.array(lr * (1 - 0.85 * np.arange(i, i + d.BLOCK) / n), j.float32)
        for i in range(0, n, d.BLOCK)
    ]


def noise(n, seed):
    return R.gumbel(R.PRNGKey(seed), (d.CAP, n, 4))


def fresh(seeds):
    return jax.vmap(a.init)(
        run_study.keys(seeds, 2001), run_study.fresh("notes", seeds)
    )


def startup(params, seeds, bank, visible):
    return jax.vmap(a.start, in_axes=(0, 0, None))(
        params, run_study.keys(seeds, 2002 if visible else 2003), bank
    )


def pilot():
    bank, val, _ = e.maps(Path("runs"))
    print(
        jax.devices()[0].device_kind,
        bank.legs.shape,
        np.asarray(bank.legs).sum(1).mean(),
        flush=True,
    )
    eps = noise(len(val.start), 11034)
    base = fresh(d.PILOT)
    nav = base
    trained, _ = source(d.PILOT)
    for arm in ["lesson", "reader", "scratch", "nav", "both"]:
        visible = arm == "lesson"
        mode = j.int32(d.LESSON if visible else d.FREIGHT)
        params = nav if arm in ("nav", "both") else base
        if arm in ("reader", "both"):
            params = {**params, "reader": trained}
        state = startup(params, d.PILOT, bank, visible)
        cost = []
        curve = []
        for lr in [None, *rates(d.LESSONS if visible else d.LIMIT)]:
            if lr is not None:
                jax.block_until_ready((state, lr))
                t = perf_counter()
                state, m = a.block(state, lr, bank, mode)
                jax.block_until_ready((state, m))
                cost.append(perf_counter() - t)
            test, _, reader = a.evaluate(state.params, val, eps, mode)
            res = np.asarray(test)
            correct = (np.asarray(reader).argmax(-1) == np.asarray(e.PERM)).mean((1, 2))
            curve.append(res)
            print(
                arm,
                len(cost) * d.BLOCK,
                "pass",
                res[:, :, 0].mean(1).round(3),
                "stops",
                res[:, :, 2].mean().round(2),
                "lookup",
                correct.round(2),
                "s",
                round(sum(cost), 2),
                flush=True,
            )
        if visible:
            nav = state.params
        np.savez(Path("runs") / f"pilot-{arm}.npz", validation=curve, seconds=cost)


if __name__ == "__main__":
    pilot()
