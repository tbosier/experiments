"""Can reward train a small memory writer? Same frozen Transformer readout throughout."""

import argparse
from pathlib import Path
from time import perf_counter

import courier as c
import jax
import jax.numpy as j
import numpy as np
import optax
import retention as ret
import settings as s
import world as w
from run_study import keys
from world import R

STEPS = 128
TRIPS = 256
LEARN = optax.adam(0.1)
METHODS = ("deduplicate", "reward", "shuffled", "rare")


def log_probability(scores, picks):
    # Gumbel top-k draws an ordered sample without replacement. Sum the
    # four conditional log probabilities for its REINFORCE update.
    def remove(remaining, k):
        lp = j.take_along_axis(jax.nn.log_softmax(remaining), k[:, None], axis=1)
        return remaining.at[j.arange(TRIPS), k].set(-j.inf), lp[:, 0]

    return jax.lax.scan(remove, scores, picks.T)[1].sum(0)


def train_one(p, key):
    init = j.zeros(20)
    start = (init, LEARN.init(init))

    def step(state, key):
        a, b, counts = state
        gkey, mix, choose, response = R.split(key, 4)
        g = c.draw(gkey, TRIPS, s.LONG)
        stream = R.permutation(mix, c.observations(g)[:, :-1], axis=1, independent=True)
        noise = R.gumbel(choose, stream.shape)
        toss = R.gumbel(response, (TRIPS, 4))

        def observe(st, sham):
            table, opt = st
            selected = jax.lax.top_k(table[stream] + noise, 4)[1]
            kept = j.take_along_axis(stream, selected, 1)
            tokens = j.concatenate([kept, g.customer[:, None] + 20], 1)
            logits, _ = c.forward(p, tokens, "transformer", True)
            reward = (j.argmax(logits[:, 0] + toss, -1) == g.answer).astype(j.float32)
            credit = j.roll(reward, 1) if sham else reward
            adv = credit - credit.mean()

            def loss(theta):
                return -(log_probability(theta[stream], selected) * adv).mean()

            grad = jax.grad(loss)(table)
            update, opt = LEARN.update(grad, opt, table)
            metrics = j.stack([reward.mean(), (kept < 16).sum(1).mean()])
            return (optax.apply_updates(table, update), opt), metrics

        a, ma = observe(a, False)
        b, mb = observe(b, True)
        return (a, b, counts + j.bincount(stream.ravel(), length=20)), j.stack([ma, mb])

    (a, b, counts), history = jax.lax.scan(
        step, (start, start, j.zeros(20, j.int32)), R.split(key, STEPS)
    )

    def rank(x):
        return j.argsort(j.argsort(x)).astype(j.uint8)

    return (
        history,
        j.stack([a[0], b[0]]),
        counts,
        j.stack([rank(a[0]), rank(b[0]), rank(-counts)]),
    )


fit = jax.jit(jax.vmap(train_one))


@jax.jit
def compile_memory(loaded, rank, arrivals):
    def one(p, tables):
        fallback = ret.lookup(p)

        def step(buf, t):
            # Skip a repeat if already present. Lower-ranked tokens can never
            # reenter as the minimum priority only increases.
            other = j.where((buf == t[:, None]).any(-1), j.uint8(255), t)
            data = j.concatenate([buf, other[:, None]], 1)
            scores = j.where(
                data == 255, -1, fallback[j.minimum(data, 19)].astype(j.int32)
            )
            order = j.argsort(-scores, axis=1, stable=True)[:, :4]
            return j.take_along_axis(data, order, 1), None

        dedup = jax.lax.scan(
            step, j.full((len(arrivals), 4), 255, j.uint8), arrivals.T
        )[0]
        saved = jax.vmap(lambda table: ret.retain(table, arrivals))(tables)
        return j.concatenate([dedup[None], saved])

    return jax.vmap(one)(loaded, rank)


def run(root, dest):
    dest.mkdir(exist_ok=True, parents=True)
    notes = np.fromfile(root / "test" / "notes.bin", np.uint8).reshape(-1, 4)
    with np.load(root / "test" / "trials.npz") as z:
        arrivals = ret.shuffle(
            jax.device_put(np.concatenate([notes, 16 + z["road"][:, : s.LONG]], 1))
        )
    hashes = {}
    times = []
    for offset in range(0, len(s.SEEDS), s.GROUP):
        group = s.SEEDS[offset : offset + s.GROUP]
        model = ret.model(root, group[0])
        streams = keys(group, 600)
        if offset == 0:
            jax.block_until_ready(fit(model, keys(group, 601)))
        jax.block_until_ready((model, streams))
        t = perf_counter()
        history, logits, counts, rank = jax.block_until_ready(fit(model, streams))
        times.append(perf_counter() - t)
        saved = np.asarray(compile_memory(model, rank, arrivals))
        assert saved.max() < 20
        assert (np.diff(np.sort(saved[:, 0], axis=-1), axis=-1) != 0).all()
        raw = dest / f"memory-{group[0]}.bin"
        raw.write_bytes(saved.tobytes())
        info = dest / f"fit-{group[0]}.npz"
        np.savez(info, history=history, logits=logits, counts=counts, rank=rank)
        for path in (raw, info):
            hashes[path.name] = w.digest(path)
        print(group, round(times[-1], 3), (saved < 16).mean((0, 2, 3)) * 4, flush=True)
    w.save_json(dest / "files.json", hashes)
    w.save_json(
        dest / "cost.json",
        {"group": s.GROUP, "steps": STEPS, "batch": TRIPS, "train_s": times},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("write", "read", "verify"))
    cli.add_argument("--root", type=Path, default=Path("runs"))
    cli.add_argument("--destination", type=Path)
    a = cli.parse_args()
    dest = a.destination or a.root / "writer"
    if a.mode == "write":
        run(a.root, dest)
    else:
        ret.read(a.root, dest, a.mode == "verify", METHODS)
