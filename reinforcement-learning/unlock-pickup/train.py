"""Three independent policies run side by side on the GPU. Resume from verified files."""

import argparse
import time
from pathlib import Path

import evaluate as ev
import flax.serialization as ser
import jax
import numpy as np
import pilot as p
import world as w
from safetensors.numpy import load_file, save_file

PILOT = 1009
SEEDS = (301, 302, 303, 304, 305, 306)
MAPS = Path("runs/maps")
clock = time.perf_counter


def restore(path, like, expected):
    assert w.digest(path) == expected, path
    state = ser.from_bytes(like, path.read_bytes())
    return jax.device_put(state)


def same(a, b):
    return jax.tree.structure(a) == jax.tree.structure(b) and all(
        np.array_equal(x, y)
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True)
    )


def save_state(path, state):
    host = jax.device_get(state)
    temp = path.with_suffix(".tmp")
    temp.write_bytes(ser.to_bytes(host))
    temp.replace(path)
    restored = ser.from_bytes(host, path.read_bytes())
    assert same(host, restored)
    return w.digest(path)


def write_net(path, params):
    host = jax.device_get(params)
    save_file(host, path)
    assert same(host, load_file(path))
    return w.digest(path)


def setup(folder, bank, val, other):
    s = p.initialize([PILOT] * 3, ["scratch", "empty", "full"], bank)
    lr = p.rates(["scratch", "empty", "full"], 0, p.INTERVAL)
    jax.block_until_ready((s, lr))
    t = clock()
    train = jax.jit(p.train_block).lower(s, bank, lr).compile()
    score = {}
    for b in (val, *other):
        if len(b.age) not in score:
            score[len(b.age)] = ev.evaluate.lower(s.params, b, ev.VAL, 1.0).compile()
    compile_s = clock() - t
    t = clock()
    warm, metrics = train(s, bank, lr)
    jax.block_until_ready(warm)
    warm_s = clock() - t
    assert np.isfinite(np.asarray(metrics)).all()
    t = clock()
    for b in (val, *other):
        jax.block_until_ready(score[len(b.age)](s.params, b, ev.VAL, 1.0))
    warm_eval = clock() - t
    setup_info = {
        "compile_s": compile_s,
        "warm_training_s": warm_s,
        "warm_eval_s": warm_eval,
        "warm_actions": p.ACTIONS * 3 * p.INTERVAL,
        "gpu": jax.devices()[0].device_kind,
        "jax": jax.__version__,
        "params": sum(x.size for x in s.params.values()) // 3,
        "maps": w.digest(MAPS / "maps.npz"),
        "columns": ev.COLUMNS,
        "block": p.INTERVAL,
        "actions_per_update": p.ACTIONS,
        "updates": p.BUDGET,
        "preparation": p.LESSONS,
    }
    w.save_json(folder / f"setup-{time.time_ns()}.json", setup_info)
    print("Setup", setup_info, flush=True)
    return train, score


def group(out, name, arms, seeds, train, score, bank, val, lessons, test):
    dest = out / name
    dest.mkdir(exist_ok=True)
    meta = dest / "curve.json"
    report = {"arms": arms, "seeds": seeds, "rows": []}
    first = 0
    s = p.initialize(seeds, arms, bank)
    if arms[0] == "reset":
        first = p.LESSONS
        source = out / f"full-{seeds[0]}"
        parent = next(
            r for r in w.read(source / "curve.json")["rows"] if r["step"] == first
        )
        original = restore(source / parent["state"], s, parent["sha"])
        params = {**original.params, **{k: s.params[k] for k in ("action", "ba")}}
        report["parent"] = parent["sha"]
        s = original._replace(params=params)
    if meta.exists():
        report = w.read(meta)
        assert report["arms"] == arms and report["seeds"] == seeds
        row = report["rows"][-1]
        s = restore(dest / row["state"], s, row["sha"])
        first = row["step"] + p.INTERVAL
    for step in range(first, p.BUDGET + 1, p.INTERVAL):
        wall = 0.0
        metrics = None
        if step > 0 and not (arms[0] == "reset" and step == p.LESSONS):
            if step == p.LESSONS + p.INTERVAL and any(
                a not in ("scratch", "joint") for a in arms
            ):
                s = p.update_part(s, arms, seeds, bank)
            lr = p.rates(arms, step - p.INTERVAL, p.INTERVAL)
            jax.block_until_ready((s, lr))
            t = clock()
            s, metrics = train(s, bank, lr)
            jax.block_until_ready((s, metrics))
            wall = clock() - t
            assert np.isfinite(np.asarray(metrics)).all(), (name, step)
        t = clock()
        actual = np.asarray(s.carry.board.task)
        for i, arm in enumerate(arms):
            expected = arm if step <= p.LESSONS or arm == "joint" else "scratch"
            assert np.array_equal(actual[i], p.assignments(expected)), (arm, step)
        data = {"val": np.asarray(score[len(val.age)](s.params, val, ev.VAL, 1.0))}
        val_s = clock() - t
        t = clock()
        if step in (p.LESSONS, p.BUDGET):
            data["lessons"] = np.asarray(
                score[len(lessons.age)](s.params, lessons, ev.TEST + 1, 1.0)
            )
        if step == p.BUDGET and test is not None:
            data["test"] = np.asarray(
                score[len(test.age)](s.params, test, ev.TEST, 1.0)
            )
            data["greedy"] = np.asarray(
                score[len(test.age)](s.params, test, ev.TEST, 0.0)
            )
        extra_s = clock() - t
        t = clock()
        if metrics is not None:
            data["train"] = np.asarray(metrics)
        path = dest / f"state-{step:03d}.msgpack"
        sha = save_state(path, s)
        row = {
            "lanes": [np.bincount(a, minlength=5).tolist() for a in actual],
            "step": step,
            "train_s": wall,
            "val_s": val_s,
            "extra_eval_s": extra_s,
            "state": path.name,
            "state_bytes": path.stat().st_size,
            "sha": sha,
        }
        if step in (0, p.LESSONS, p.BUDGET):
            row["net_sha"] = write_net(
                dest / f"policy-{step:03d}.safetensors", s.params
            )
        np.savez(dest / f"scores-{step:03d}.npz", **data)
        row["save_s"] = clock() - t
        report["rows"].append(row)
        w.save_json(meta, report)
        show = (data["val"][:, :, [2, 3, 4, 0]] > 0).mean(1)
        print(
            name,
            step,
            round(wall, 3),
            "key/open/free/win",
            np.round(show * 100).astype(int).tolist(),
            flush=True,
        )
        if "lessons" in data:
            print(
                "Lesson scores",
                np.round(
                    [
                        x[:, :, 0].mean(1) * 100
                        for x in np.split(data["lessons"], np.cumsum(w.TEST_N[:3]), 1)
                    ],
                    1,
                ).T.tolist(),
                flush=True,
            )
        if "test" in data:
            print(
                "Test",
                np.round(data["test"][:, :, 0].mean(1) * 100, 2).tolist(),
                flush=True,
            )


def run(mode):
    out = Path("runs") / mode
    out.mkdir(exist_ok=True, parents=True)
    bank, val, tests = w.banks(MAPS)
    test = None if mode == "pilot" else tests[-1]
    if mode == "pilot":
        # Use only train maps to check drills in the throughput pilot.
        starts = np.cumsum((0, *w.TRAIN_N))
        lessons = w.combine(
            [
                w.subset(bank, slice(start, start + size))
                for start, size in zip(starts, w.TEST_N[:-1])
            ]
        )
    else:
        lessons = ev.lesson_bank(tests)
    train, score = setup(
        out, bank, val, [lessons] + ([test] if test is not None else [])
    )
    batches = (
        [("pilot", ["scratch", "empty", "full"], [PILOT] * 3)]
        if mode == "pilot"
        else [
            (f"{a}-{seed}", [a] * 3, list(range(seed, seed + 3)))
            for seed in SEEDS[::3]
            for a in p.ARMS
        ]
    )
    for name, arms, seeds in batches:
        group(out, name, arms, seeds, train, score, bank, val, lessons, test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "main"))
    run(parser.parse_args().mode)
