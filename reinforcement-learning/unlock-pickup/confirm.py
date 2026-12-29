"""Repeat the central comparison and control for the optimizer reset on new target maps."""

from pathlib import Path

import evaluate as ev
import jax
import numpy as np
import train
import world as w

SEEDS = tuple(range(401, 413))
ARMS = ("scratch", "empty", "full", "restart")


def held_out(out):
    path = out / "held-out.npz"
    info = out / "held-out.json"
    if not info.exists():
        temp = jax.jit(jax.vmap(lambda k: w.generate(w.TARGET, k)))(
            w.R.split(w.R.PRNGKey(733888), 1024)
        )
        names = w.to_dict(temp)
        with np.load(train.MAPS / "maps.npz") as bank:
            d = {
                k: np.concatenate([bank["target_" + k], np.asarray(t)])
                for k, t in names.items()
            }
        off = len(d["age"]) - 1024
        idx = w.map_indices(d)
        ids = idx[idx >= off][:640]
        assert len(ids) == 640
        np.savez(path, **{k: v[ids] for k, v in d.items()})
        w.save_json(
            info,
            {
                "sha256": w.digest(path),
                "validation": 128,
                "test": 512,
                "excluded": off,
                "seeds": SEEDS,
                "arms": ARMS,
            },
        )
    assert w.read(info)["sha256"] == w.digest(path)
    with np.load(path) as data:
        b = jax.device_put(w.from_dict(data))
    return w.subset(b, slice(0, 128)), w.subset(b, slice(128, None))


def run():
    out = Path("runs/confirmation")
    out.mkdir(exist_ok=True, parents=True)
    bank, _, tests = w.banks(train.MAPS)
    val, test = held_out(out)
    lessons = ev.lesson_bank(tests)
    learn, score = train.setup(out, bank, val, [lessons, test])
    for i, base in enumerate(SEEDS[::3]):
        # Rotate batch order to spread the timing effects of other workloads.
        for arm in ARMS[i:] + ARMS[:i]:
            train.group(
                out,
                f"{arm}-{base}",
                [arm] * 3,
                list(range(base, base + 3)),
                learn,
                score,
                bank,
                val,
                lessons,
                test,
            )


if __name__ == "__main__":
    run()
