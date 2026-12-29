"""Fit PPO agents and archive complete checkpoints with per-block validation and timing."""

import argparse
import time
from pathlib import Path
from time import perf_counter as clock

import courier as c
import jax
import jax.numpy as j
import numpy as np
import settings as s
import train
import world as w
from safetensors.numpy import load_file
from world import R


def keys(seeds, stream):
    return jax.vmap(lambda i: R.fold_in(R.PRNGKey(i), stream))(j.array(seeds, j.int32))


def batches(seeds, stream):
    k = jax.vmap(lambda key: R.split(key, s.UPDATES))(keys(seeds, stream)).swapaxes(
        0, 1
    )
    rate = 1 - 0.85 * j.arange(s.UPDATES) / s.UPDATES
    return [
        (k[i : i + s.BLOCK], rate[i : i + s.BLOCK])
        for i in range(0, s.UPDATES, s.BLOCK)
    ]


def fresh(arm, seeds):
    return jax.vmap(lambda key: c.init(key, arm))(keys(seeds, 0))


def evaluate(p, tokens, noise, arm):
    def one(p):
        logits, _ = c.forward(p, tokens, arm, True)
        return j.argmax(logits[:, 0] + noise, -1).astype(j.uint8)

    return jax.vmap(one)(p)


def functions(arm, gap, root):
    t = clock()
    g = c.draw(R.PRNGKey(20900 + gap), s.VALID, gap)
    validation = c.observations(g)
    noise = R.gumbel(R.PRNGKey(30900 + gap), (s.VALID, s.N))
    params = fresh(arm, s.PILOT)
    state = params, jax.vmap(c.OPT.init)(params)
    k, r = batches(s.PILOT, 30)[0]
    jax.block_until_ready((state, k, r, validation, noise))
    init_s = clock() - t
    t = clock()
    run = (
        jax.jit(lambda st, k, r: c.block(st, k, r, arm, gap))
        .lower(state, k, r)
        .compile()
    )
    score = (
        jax.jit(lambda p, x, n: evaluate(p, x, n, arm))
        .lower(params, validation, noise)
        .compile()
    )
    compile_s = clock() - t
    t = clock()
    jax.block_until_ready(run(state, k, r))
    warm = clock() - t
    t = clock()
    jax.block_until_ready(score(params, validation, noise))
    info = {
        "arch": arm,
        "gap": gap,
        "jax": jax.__version__,
        "device": jax.devices()[0].device_kind,
        "params": sum(x.size for x in params.values()) // s.GROUP,
        "init_s": init_s,
        "compile_s": compile_s,
        "warm_s": warm,
        "eval_warm_s": clock() - t,
        "actions": s.BLOCK * s.GROUP * (gap + 1) * s.BATCH,
    }
    w.save_json(root / f"setup-{arm}-{gap}-{time.time_ns()}.json", info)
    print("setup", info, flush=True)
    return run, score, validation, noise, g.answer


def phase(root, arm, seeds, label, gap, funcs):
    folder = root / arm / str(seeds[0]) / label
    folder.mkdir(parents=True, exist_ok=True)
    prior = None
    if label == "transfer":
        source = folder.parent / "short"
        prior = w.read(source / "record.json")["files"]["end.safetensors"]
        assert w.digest(source / "end.safetensors") == prior
        p = jax.device_put(load_file(source / "end.safetensors"))
    else:
        p = fresh(arm, seeds)
    meta = folder / "record.json"
    if meta.exists():
        info = w.read(meta)
        assert info["parent"] == prior and info["seeds"] == list(seeds)
        assert info["gap"] == gap and info["updates"] == s.UPDATES
        for name, sha in info["files"].items():
            assert w.digest(folder / name) == sha
        return
    run, score, tokens, noise, target = funcs
    stream = 1 if label == "short" else 2
    data = batches(seeds, stream)
    state = p, jax.vmap(c.OPT.init)(p)
    jax.block_until_ready((state, data))
    seconds = []
    metrics = []
    curve = []
    snaps = []
    t = clock()

    def check(st):
        snaps.append(st[0])
        pred = score(st[0], tokens, noise)
        curve.append(np.asarray(pred == target[None, :]))

    check(state)
    for k, r in data:
        start = clock()
        state, m = run(state, k, r)
        jax.block_until_ready((state, m))
        seconds.append(clock() - start)
        metrics.append(np.asarray(m))
        check(state)
    assert np.isfinite(metrics).all()
    elapsed = clock() - t
    curve = np.stack(curve)
    hit = curve.mean(-1) >= s.THRESHOLD
    pair = hit[:-1] & hit[1:]
    k = np.where(pair.any(0), pair.argmax(0) + 1, len(curve) - 1)
    chosen = jax.tree.map(
        lambda *v: j.stack([q[i] for i, q in enumerate(v)]), *(snaps[i] for i in k)
    )
    np.savez(
        folder / "scores.npz",
        val=curve,
        train=np.concatenate(metrics),
        seconds=seconds,
        selected=k,
    )
    files = {
        "end.safetensors": train.write_net(folder / "end.safetensors", state[0]),
        "selected.safetensors": train.write_net(
            folder / "selected.safetensors", chosen
        ),
        "state.msgpack": train.save_state(folder / "state.msgpack", state),
        "scores.npz": w.digest(folder / "scores.npz"),
    }
    w.save_json(
        meta,
        {
            "files": files,
            "arch": arm,
            "stage": label,
            "seeds": list(seeds),
            "parent": prior,
            "gap": gap,
            "stream": stream,
            "updates": s.UPDATES,
            "interval": s.BLOCK,
            "steps_per_update": (gap + 1) * s.BATCH,
            "train_s": sum(seconds),
            "train_eval_s": elapsed,
        },
    )
    print(
        arm,
        seeds[0],
        label,
        round(sum(seconds), 2),
        curve.mean((1, 2)).round(3),
        curve[-1].mean(-1).round(3),
        np.mean(metrics[-1], (0, 1)).round(3),
        flush=True,
    )


def main(pilot):
    root = Path("runs") / ("pilot" if pilot else "main")
    root.mkdir(parents=True, exist_ok=True)
    if pilot:
        s.BLOCK = s.PILOT_BLOCK
    seeds = s.PILOT if pilot else s.SEEDS
    groups = [seeds[i : i + s.GROUP] for i in range(0, len(seeds), s.GROUP)]
    for arm in ("transformer", "notes", "gru", "slow"):
        for gap in (s.SHORT, s.LONG):
            funcs = functions(arm, gap, root)
            for group in groups:
                for name in ["short"] if gap == s.SHORT else ["direct", "transfer"]:
                    phase(root, arm, group, name, gap, funcs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    main(parser.parse_args().pilot)
