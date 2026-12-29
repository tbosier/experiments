"""Distill recorded recurrent examples, with no simulator or teacher access in the updates."""

import argparse
import time
from pathlib import Path
from typing import NamedTuple

import evaluate as ev
import jax
import jax.numpy as j
import numpy as np
import pilot as p
import train
import world as w
from safetensors.numpy import load_file
from world import R, tree

LENGTH = 32
PER_TASK = 64
SIZES = (2, 16, 64)
UPDATES = 512
CHECKS = (64, 256, 512)
TASKS = (w.KEY, w.COLLECT, w.EXCHANGE, w.TARGET)
clock = time.perf_counter


class Book(NamedTuple):
    tiles: jax.Array
    prev: jax.Array
    logits: jax.Array


class Student(NamedTuple):
    params: dict
    opt: tuple
    key: jax.Array
    count: jax.Array


def record(teacher, sub, tasks, key, bank):
    # One sequence per lane. Pack 13 possible tiles and 12 colors into one byte.
    n = len(tasks)
    k1, k2, k3 = R.split(key, 3)
    b = w.sample(bank, tasks, R.uniform(k1, (n,)))
    noise = R.gumbel(k2, (LENGTH, n, 6))
    draws = R.uniform(k3, (LENGTH, n))

    def one(c, random):
        g, d = random
        obs = w.observe(c.board)
        hidden, logits, _ = p.act(teacher, c.h, obs, c.prev, c.reward)
        a = (logits + g).argmax(-1).astype(j.int32)
        nxt, r, done, _ = w.step(c.board, a)
        new = w.where(done, w.sample(bank, tasks, d), nxt)
        after = p.Carry(
            new,
            j.where(done[:, None], 0.0, hidden),
            j.where(done, 6, a),
            j.where(done, 0.0, r),
        )
        notes = Book(
            obs[..., 0] * 12 + obs[..., 1],
            c.prev.astype(j.uint8),
            logits.astype(j.float16),
        )
        return after, (notes, done, r)

    _, (book, done, r) = jax.lax.scan(one, p.blank(b), (noise, draws))
    return tree.map(
        lambda t: t.swapaxes(0, 1).reshape((sub, PER_TASK, LENGTH, *t.shape[2:])), book
    ), j.stack([done.sum(), (r > 0).sum()])


def capture(old, new, keys, bank):
    def one(a, b, k):
        lesson, task = R.split(k)
        x, ds = record(a, 3, j.repeat(j.array(TASKS[:-1]), PER_TASK), lesson, bank)
        y, dt = record(b, 1, j.full(PER_TASK, w.TARGET), task, bank)
        return w.combine([x, y]), j.stack([ds, dt])

    return jax.vmap(one)(old, new, keys)


def loss(params, notes):
    x = notes.tiles
    obs = j.stack([x // 12, x % 12], axis=-1)
    h = j.zeros((obs.shape[1], p.H))
    logits, _ = p.sequence(params, h, obs, notes.prev, j.zeros(notes.prev.shape))
    y = notes.logits.astype(j.float32)
    delta = logits - y
    ce = -(jax.nn.log_softmax(logits / 2) * jax.nn.softmax(y / 2)).sum(-1).mean() * 4
    return ce + 0.01 * j.square(delta - delta.mean(-1, keepdims=True)).mean()


def update(student, notes):
    key, k = R.split(student.key)
    idx = R.randint(k, (4, 8), 0, notes.prev.shape[1])
    batch = tree.map(
        lambda x: (
            x[j.arange(4)[:, None], idx]
            .reshape((32, LENGTH, *x.shape[3:]))
            .swapaxes(0, 1)
        ),
        notes,
    )
    val, grad = jax.value_and_grad(loss)(student.params, batch)
    changes, opt = p.OPT.update(grad, student.opt, student.params)
    lr = 0.001 * (1 - 0.9 * student.count / UPDATES)
    new = tree.map(lambda x, d: x - lr * d, student.params, changes)
    return Student(new, opt, key, student.count + 1), val


def block(students, books):
    def advance(s, _):
        return jax.vmap(update)(s, books)

    return jax.lax.scan(advance, students, None, length=64)


def load_net(src, k):
    path = src / f"policy-{k:03d}.safetensors"
    expected = next(
        r["net_sha"] for r in w.read(src / "curve.json")["rows"] if r["step"] == k
    )
    assert w.digest(path) == expected
    return jax.device_put(load_file(path))


def get_book(path):
    data = load_file(path)
    assert set(data) == set(Book._fields)
    return jax.device_put(Book(**data))


def distill(folder, start, books, keys, score, test, lessons, compiled):
    folder.mkdir(parents=True, exist_ok=True)
    meta = folder / "sleep.json"
    if meta.exists() and w.read(meta)["rows"][-1]["step"] == UPDATES:
        return
    s = jax.vmap(lambda params, k: Student(params, p.OPT.init(params), k, j.int32(0)))(
        start, keys
    )
    n = books.prev.shape[1] * books.prev.shape[2] * LENGTH
    if n not in compiled:
        t = clock()
        fn = jax.jit(block).lower(s, books).compile()
        elapsed = clock() - t
        t = clock()
        jax.block_until_ready(fn(s, books))
        compiled[n] = (fn, elapsed, clock() - t)
    fn, compile_s, warm_s = compiled[n]
    info = {
        "compile_s": compile_s,
        "warm_s": warm_s,
        "notes": n,
        "book_bytes": n * 62,
        "rows": [],
    }
    update_s = 0.0
    if meta.exists():
        info = w.read(meta)
        saved = info["rows"][-1]
        s = train.restore(folder / saved["state"], s, saved["sha"])
        update_s = saved["seconds"]
    initial = int(np.asarray(s.count)[0])
    for step in range(initial + 64, UPDATES + 1, 64):
        jax.block_until_ready((s, books))
        t = clock()
        s, ls = fn(s, books)
        jax.block_until_ready(s)
        update_s += clock() - t
        assert np.isfinite(np.asarray(ls)).all()
        if step not in CHECKS:
            continue
        t = clock()
        a = np.asarray(score[len(test.age)](s.params, test, ev.TEST, 1.0))
        b = np.asarray(score[len(lessons.age)](s.params, lessons, ev.TEST + 1, 1.0))
        c = np.asarray(score[len(test.age)](s.params, test, ev.TEST, 0.0))
        eval_s = clock() - t
        np.savez(folder / f"scores-{step:03d}.npz", test=a, lessons=b, greedy=c)
        state = folder / f"state-{step:03d}.msgpack"
        sha = train.save_state(state, s)
        net = train.write_net(folder / f"policy-{step:03d}.safetensors", s.params)
        info["rows"].append(
            {
                "step": step,
                "seconds": update_s,
                "eval_s": eval_s,
                "state": state.name,
                "sha": sha,
                "net_sha": net,
            }
        )
        w.save_json(meta, info)
        print(
            folder.name,
            n,
            step,
            round(update_s, 4),
            "success",
            (a[:, :, 0].mean(1) * 100).round(1),
            flush=True,
        )


def run(root):
    source = root / "main"
    for seed in train.SEEDS[::3]:
        for arm in p.ARMS:
            assert (
                w.read(source / f"{arm}-{seed}" / "curve.json")["rows"][-1]["step"]
                == p.BUDGET
            )
    bank, _, tests = w.banks(root / "maps")
    test, lessons = tests[-1], ev.lesson_bank(tests)
    compiled = {}
    score = {}
    gather = None
    for seed in train.SEEDS[::3]:
        out = root / "sleep" / str(seed)
        out.mkdir(exist_ok=True, parents=True)
        seeds = list(range(seed, seed + 3))
        origin = source / f"full-{seed}"
        old = load_net(origin, p.LESSONS)
        final = load_net(origin, p.BUDGET)
        fresh = load_net(origin, 0)
        if not score:
            for b in (test, lessons):
                score[len(b.age)] = ev.evaluate.lower(final, b, ev.TEST, 1.0).compile()
        if not (out / "memory.json").exists():
            keys = jax.vmap(R.PRNGKey)(j.arange(seed, seed + 3) + 185100)
            if gather is None:
                t = clock()
                gather = jax.jit(capture).lower(old, final, keys, bank).compile()
                compile_s = clock() - t
            t = clock()
            examples, counts = gather(old, final, keys, bank)
            jax.block_until_ready(examples)
            elapsed = clock() - t
            hashes = {}
            for k in SIZES:
                sub = tree.map(lambda t, k=k: t[:, :, :k], examples)
                assert sum(t.nbytes for t in sub) == len(seeds) * k * 4 * LENGTH * 62
                assert bool((sub.prev[:, :, :, 0] == 6).all())
                hashes[str(k)] = train.write_net(
                    out / f"notes-{k}.safetensors", sub._asdict()
                )
            w.save_json(
                out / "memory.json",
                {
                    "seeds": seeds,
                    "task_order": TASKS,
                    "hashes": hashes,
                    "compile_s": compile_s,
                    "collection_s": elapsed,
                    "actions_per_seed": 4 * PER_TASK * LENGTH,
                    "episodes_and_wins": np.asarray(counts).tolist(),
                },
            )
        keys = jax.vmap(R.PRNGKey)(j.arange(seed, seed + 3) + 73100)
        for k in SIZES:
            file = out / f"notes-{k}.safetensors"
            assert w.digest(file) == w.read(out / "memory.json")["hashes"][str(k)]
            books = get_book(file)
            for label, net in (("return", final), ("fresh", fresh)):
                distill(
                    out / f"{label}-{k}",
                    net,
                    books,
                    keys,
                    score,
                    test,
                    lessons,
                    compiled,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    run(parser.parse_args().root)
