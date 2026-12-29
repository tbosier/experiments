"""Check reloaded policies on CUDA, including old delayed-recall questions."""

import argparse
from pathlib import Path

import agent as a
import bank
import depot as e
import examine
import jax
import jax.numpy as j
import numpy as np
import practice as pre
import protocol as d
import simulate as sim
import train
import world as w

# Match the training run for the simulator. examine.decide uses full FP32
# for the original recall audit, set explicitly in recall() below.
jax.config.update("jax_default_matmul_precision", None)
OLD = Path("../delayed-recall/results")


def recall(reader, tokens, noise):
    with jax.default_matmul_precision("highest"):
        ids = [slice(i, i + 1024) for i in range(0, len(tokens), 1024)]
        return np.concatenate(
            [
                np.asarray(examine.decide(reader, tokens[k], noise[k], "notes")[0])
                for k in ids
            ],
            axis=1,
        )


def verify_solo(root, full, bank, test, eps):
    import solo
    from safetensors.numpy import load_file

    for seed in d.SOLO:
        folder = root / "solo" / str(seed)
        record = w.read(folder / "record.json")
        for name, digest in record["files"].items():
            if full or not name.endswith(".msgpack"):
                assert w.digest(folder / name) == digest
        if full:
            _, prior, _, init = solo.student(seed, bank)
            old = train.restore(
                folder / "prior.msgpack", prior, record["files"]["prior.msgpack"]
            )
            assert train.same(old[0], load_file(folder / "prior.safetensors"))
            assert np.asarray(old[1][1].count).item() == solo.s.EPOCHS * solo.s.UPDATES
        with np.load(folder / "data.npz") as data:
            for arm in ("scratch", "reader"):
                p = sim.unpack(folder / (arm + ".safetensors"))
                stats, _, _ = a.evaluate(p, test, eps, j.int32(d.FREIGHT))
                np.testing.assert_array_equal(stats[0], data[arm + "_test"])
                if full:
                    st = train.restore(
                        folder / (arm + ".msgpack"),
                        init,
                        record["files"][arm + ".msgpack"],
                    )
                    assert train.same(st.params, p)
                    assert (
                        np.asarray(st.opt[1].count).item()
                        == len(data[arm + "_seconds"]) * d.BLOCK * 8
                    )
    print("Checked", len(d.SOLO), "individual pairs")


def replay(root, full):
    maps, _, test = e.maps(root)
    eps = pre.noise(d.TEST, d.TEST_NOISE)
    g, noise, _ = bank.load(OLD / "test")
    tokens = j.concatenate([g.notes, 20 + g.customer[:, None]], 1)
    checkpoints = root / "recall.npz"
    historical = dict(np.load(checkpoints)) if checkpoints.exists() else {}
    verified = {}
    for offset in range(0, len(d.SEEDS), d.GROUP):
        seeds = d.SEEDS[offset : offset + d.GROUP]
        block = root / "main" / str(seeds[0])
        base = pre.fresh(seeds)
        reader, _ = pre.source(seeds)
        nav = sim.unpack(block / "lesson/single/end.safetensors")
        with np.load(
            OLD / "audit" / "notes" / str(seeds[0]) / "short/audit.npz"
        ) as saved:
            np.testing.assert_array_equal(
                recall(reader, tokens, noise), saved["restore"]
            )
        for mode, arms in {d.LESSON: ("single",), **d.TRIALS}.items():
            for arm in arms:
                key = f"{seeds[0]}-{d.NAMES[mode]}-{arm}"
                folder = block / d.NAMES[mode] / arm
                meta = w.read(folder / "record.json")
                for f, digest in meta["files"].items():
                    if full or (folder / f).exists():
                        assert w.digest(folder / f) == digest
                init = sim.combine(arm, base, nav, reader)
                end = sim.unpack(folder / "end.safetensors")
                if full:
                    state = train.restore(
                        folder / "state.msgpack",
                        pre.startup(init, seeds, maps, mode == d.LESSON),
                        meta["files"]["state.msgpack"],
                    )
                    assert train.same(state.params, end)
                    assert (np.asarray(state.opt[1].count) == meta["limit"] * 8).all()
                if arm == "frozen" or mode == d.LESSON:
                    assert train.same(init["reader"], end["reader"])
                with np.load(folder / "data.npz") as raw:
                    answers = []
                    for i, tag in enumerate(("before", "selected", "end")):
                        if tag == "selected" and not full:
                            continue
                        p = (
                            init
                            if tag == "before"
                            else end
                            if tag == "end"
                            else sim.unpack(folder / "selected.safetensors")
                        )
                        stats, actions, weights = a.evaluate(
                            p, test, eps, j.int32(mode)
                        )
                        np.testing.assert_array_equal(
                            stats, raw[tag], err_msg=key + tag
                        )
                        np.testing.assert_array_equal(
                            actions[:, :32], raw[tag + "_moves"]
                        )
                        index = [0, raw["index"], -1][i]
                        np.testing.assert_allclose(
                            weights,
                            raw["readout"][index, np.arange(d.GROUP)],
                            rtol=1e-5,
                            atol=1e-6,
                        )
                        answer = recall(p["reader"], tokens, noise)
                        if historical:
                            np.testing.assert_array_equal(answer, historical[key][i])
                        answers.append(answer)
                    verified[key] = np.stack(answers)
        print("Checked group", seeds)
    if historical:
        assert set(historical) == set(verified)
    elif full:
        np.savez_compressed(checkpoints, **verified)
    else:
        raise RuntimeError("Use --full to generate original recall scores.")
    verify_solo(root, full, maps, test, eps)
    print("Verified", len(verified), "phases on", jax.devices()[0].device_kind)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs"))
    cli.add_argument(
        "--full",
        action="store_true",
        help="Require selected weights and complete optimizer snapshots.",
    )
    args = cli.parse_args()
    replay(args.root, args.full)
