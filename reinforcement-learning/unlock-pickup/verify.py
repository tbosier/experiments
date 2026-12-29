"""GPU regression checks for model restoration, held-out scores, maps and optimizer state."""

import argparse
from pathlib import Path

import confirm
import evaluate as ev
import jax
import numpy as np
import pilot as p
import sleep
import train
import world as w
from safetensors.numpy import load_file


def check(root, all_files):
    bank, _, tests = w.banks(root / "maps")
    sets = [("main", (301, 304), p.ARMS if all_files else ("full",), tests[-1])]
    if all_files:
        sets.append(
            (
                "confirmation",
                confirm.SEEDS[::3],
                confirm.ARMS,
                confirm.held_out(root / "confirmation")[1],
            )
        )
    count = 0
    for phase, bases, arms, test in sets:
        for base in bases:
            src = root / phase / f"full-{base}"
            initial = sleep.load_net(src, 0)
            for arm in arms:
                folder = root / phase / f"{arm}-{base}"
                data = w.read(folder / "curve.json")
                if arm != "reset":
                    assert train.same(initial, sleep.load_net(folder, 0))
                else:
                    reset = sleep.load_net(folder, 128)
                    full = sleep.load_net(src, 128)
                    assert train.same(
                        reset,
                        {**full, "action": initial["action"], "ba": initial["ba"]},
                    )
                end = sleep.load_net(folder, 512)
                if all_files:
                    row = data["rows"][-1]
                    template = p.initialize(data["seeds"], data["arms"], bank)
                    s = train.restore(folder / row["state"], template, row["sha"])
                    assert train.same(s.params, end)
                    n = (
                        p.BUDGET
                        if arm in ("scratch", "joint")
                        else p.BUDGET - p.LESSONS
                    )
                    assert np.all(np.asarray(s.opt[1].count) == n * p.EPOCHS * p.MINIS)
                with np.load(folder / "scores-512.npz") as z:
                    scores = np.asarray(ev.evaluate(end, test, ev.TEST, 1.0))
                    np.testing.assert_allclose(scores, z["test"], rtol=0, atol=1e-6)
                count += 3
            if phase == "main":
                for size in sleep.SIZES:
                    file = root / "sleep" / str(base) / f"notes-{size}.safetensors"
                    notes = load_file(file)
                    assert notes["tiles"].shape == (3, 4, size, 32, 7, 7)
                    assert (notes["prev"][:, :, :, 0] == 6).all()
                    if all_files:
                        for start in ("return", "fresh"):
                            sub = file.parent / f"{start}-{size}"
                            net = jax.device_put(
                                load_file(sub / "policy-512.safetensors")
                            )
                            scores = np.asarray(ev.evaluate(net, test, ev.TEST, 1.0))
                            with np.load(sub / "scores-512.npz") as z:
                                np.testing.assert_allclose(
                                    scores, z["test"], rtol=0, atol=1e-6
                                )
                            count += 3
    print(
        "Verified",
        count,
        "restored policies on",
        count * 512,
        "test episodes on",
        jax.devices()[0].device_kind,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all", action="store_true", help="Also check the optional releases."
    )
    parser.add_argument("--root", type=Path, default=Path("results"))
    args = parser.parse_args()
    check(args.root, args.all)
