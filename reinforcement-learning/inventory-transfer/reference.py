"""Calibrate safety-stock multipliers and sale purchases on separate business panels."""

import itertools
from pathlib import Path
from time import perf_counter

import design as d
import jax
import jax.numpy as j
import measure as a
import numpy as np
from jax import random as r

import learner as l


def grid():
    return np.array(
        list(
            itertools.product(
                [-0.5, 0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
                [
                    1.25,
                    1.5,
                    1.65,
                    1.75,
                    1.85,
                    1.9,
                    1.95,
                    2.0,
                    2.1,
                    2.25,
                    2.5,
                    2.75,
                    3.0,
                ],
                [0.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                [0.0, 0.25, 0.50, 0.75],
            )
        ),
        np.float32,
    )


def main(root):
    root.mkdir(exist_ok=True, parents=True)
    val = l.cases(r.PRNGKey(d.V_KEY), d.TARGET, d.VALID)
    test = l.cases(r.PRNGKey(d.T_KEY), d.TARGET, d.TEST)
    options = grid()
    zs = [j.asarray(x) for x in options]
    jax.block_until_ready((val, test, zs))
    start = perf_counter()
    jax.block_until_ready(l.reference(zs[0], val))
    compile_s = perf_counter() - start
    start = perf_counter()
    panels = []
    for z in zs:
        data = np.asarray(l.reference(z, val))
        panels.append(data.reshape(2, -1, len(d.METRICS)).sum(1, dtype=np.float64))
    panels = np.stack(panels)
    selected = a.choose(options, panels)
    train_s = perf_counter() - start
    print("tuning", len(zs), train_s, "s")
    raw = {}
    for name, index in selected.items():
        raw[name] = np.asarray(l.reference(zs[index], test))
        print(name, options[index], a.pooled(panels[index]), a.pooled(raw[name]))
    np.savez_compressed(root / "rules.npz", grid=options, panels=panels, **raw)
    a.write_json(
        root / "rules.json",
        {
            "chosen": selected,
            "compile_s": compile_s,
            "time_s": train_s,
            "sha": a.sha(root / "rules.npz"),
            "device": jax.devices()[0].device_kind,
            "jax": jax.__version__,
        },
    )


if __name__ == "__main__":
    main(Path("runs/main"))
