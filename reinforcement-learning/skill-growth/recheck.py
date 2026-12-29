"""Replay archived policies on their original maps and check the optional optimizer snapshots."""

import argparse
from pathlib import Path

import design as d
import jax
import jax.numpy as j
import numpy as np
import pilot as p
import train
import workshop as env
import world as w
from courses import N_LESSONS, TARGETS
from safetensors.numpy import load_file
from study import duplicate, evaluate, initial, start


def check(folder, complete):
    bank, old, _, tests = env.banks(folder)
    old = duplicate(old)
    n = 0
    episodes = 0
    for record in sorted((folder / "main").rglob("record.json")):
        dest = record.parent
        info = w.read(record)
        targets = info["targets"]
        if not complete and (targets or dest.name in ("repeat2", "repeat3")):
            continue
        for name, digest in info["hashes"].items():
            if complete or name != "resume.msgpack":
                assert w.digest(dest / name) == digest
        params = jax.device_put(load_file(dest / "policy.safetensors"))
        assert sum(t.size for t in params.values()) == 44695 * d.GROUP
        n += d.GROUP
        with np.load(dest / "data.npz") as data:
            if "old" in data:
                predictions = evaluate(params, old, [80651] * d.GROUP)
                np.testing.assert_array_equal(predictions, data["old"])
                episodes += predictions.size
            if targets:
                b = w.subset(tests, j.array(targets) - N_LESSONS)
                for field, net in (
                    ("test", params),
                    (
                        "selected",
                        jax.device_put(load_file(dest / "selected.safetensors")),
                    ),
                ):
                    predictions = evaluate(net, b, [60200 + x for x in targets])
                    np.testing.assert_array_equal(predictions, data[field])
                    episodes += predictions.size
                n += d.GROUP
            elif dest.name == "full":
                for i, t in enumerate(TARGETS):
                    pred = evaluate(
                        params, duplicate(w.subset(tests, i)), [60200 + t] * d.GROUP
                    )
                    with np.load(dest.parent / "games" / f"{t}-full" / "data.npz") as z:
                        np.testing.assert_array_equal(pred, z["zero"])
                    episodes += pred.size
            if complete:
                seeds = j.array(info["seeds"], j.int32)
                template = start(
                    initial(seeds),
                    seeds,
                    j.array(info["streams"], j.int32),
                    bank,
                    j.array(data["lanes"], j.int32),
                )
                state = train.restore(
                    dest / "resume.msgpack", template, info["hashes"]["resume.msgpack"]
                )
                assert train.same(state.params, params)
                np.testing.assert_array_equal(
                    np.asarray(state.carry.board.task), data["lanes"]
                )
                assert np.all(
                    np.asarray(state.opt[1].count)
                    == info["budget"] * p.EPOCHS * p.MINIS
                )
    assert n == (158 + 144 if complete else 10) * d.GROUP
    print(
        f"Verified {n} stored policies on {episodes:,} episodes on {jax.devices()[0].device_kind}"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("results"))
    cli.add_argument("--all", action="store_true")
    args = cli.parse_args()
    check(args.root, args.all)
