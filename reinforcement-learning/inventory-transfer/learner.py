"""Learn a shared safety-stock rule by differentiating through inventory flows."""

from functools import partial

import design as d
import jax
import jax.numpy as j
import market as m
import optax
from jax import random as r

VARIABLES = 18
OPT = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(0.008))


def init(seed):
    def weights(index, rows, cols, scale=1.0):
        return (
            r.normal(r.fold_in(r.PRNGKey(seed), index), (rows, cols))
            * scale
            / j.sqrt(float(rows))
        )

    return {
        "w": weights(0, VARIABLES, d.WIDTH),
        "b": j.zeros(d.WIDTH),
        "v": weights(1, d.WIDTH, d.WIDTH),
        "c": j.zeros(d.WIDTH),
        "head": weights(2, d.WIDTH, 2, 0.15),
        "offset": j.zeros(2),
    }


def levels(p, net):
    mu, cover, vol = m.quantities(net)
    hub = j.arange(len(mu))[:, None] == 0
    alt = net.routes

    # Information shared along backup edges (cost, traffic, timeliness,
    # and potential inbound fallback traffic) and with the supply hub.
    def regional(x):
        return j.concatenate([j.zeros_like(x[:1]), x])

    valid = net.enabled
    alt_mu = net.rate[alt]
    inbound = j.zeros_like(net.rate).at[alt].add(valid * net.rate)
    fraction = net.rate / (1 + alt_mu + net.rate)
    features = [
        hub,
        j.broadcast_to(net.prices[0] * net.discount.max(), mu.shape),
        mu / (mu + 18),
        cover / 5,
        net.delay / 3,
        net.risk * 3,
        vol / (mu + 1),
        net.rent * 2,
        net.freight * 3,
        regional(valid),
        regional(valid * (net.travel <= net.promise)),
        regional(valid * fraction),
        regional(valid * net.rent[1:][alt]),
        regional(inbound / (1 + net.rate + inbound)),
        regional(net.spread),
        regional(net.surge * 10),
        j.broadcast_to(net.risk[0] * 3, mu.shape),
        j.broadcast_to(cover[0] / 5, mu.shape),
    ]
    values = j.stack(j.broadcast_arrays(*features), -1).astype(j.float32)
    y = j.tanh(values @ p["w"] + p["b"])
    y = j.tanh(y @ p["v"] + p["c"])
    raw = y @ p["head"] + p["offset"]
    safety = 5.5 * jax.nn.sigmoid(raw[..., 0] - 1.8)
    advance = 8.0 * jax.nn.sigmoid(raw[0, :, 1] - 1.5)
    return m.schedule(net, mu, mu * cover + safety * vol, advance)


def objective(p, b):
    def one(world):
        row = m.score(world, levels(p, world.net))
        demand, lost, late = row[:3]
        cost = row[5:8].sum()
        return (cost + 42 * lost + 9 * late) / demand, row

    losses, raw = jax.vmap(one)(b)
    return losses.mean(), raw.sum(0)


@partial(jax.jit, static_argnames=("size",))
def train(state, keys, size):
    def update(state, key):
        params, optimizer = state
        world = m.batch(key, size, d.DAYS, d.BATCH)
        (loss, raw), grad = jax.value_and_grad(objective, has_aux=True)(params, world)
        change, opt = OPT.update(grad, optimizer, params)
        return (optax.apply_updates(params, change), opt), j.concatenate(
            [j.array([loss, optax.global_norm(grad)]), raw]
        )

    return jax.lax.scan(update, state, keys)


@jax.jit
def evaluate(p, b):
    return jax.vmap(lambda w: m.score(w, levels(p, w.net)))(b)


@jax.jit
def reference(z, b):
    return jax.vmap(lambda w: m.score(w, m.base(w.net, z)))(b)


@partial(jax.jit, static_argnames=("size", "count"))
def cases(key, size, count):
    return m.batch(key, size, d.EVAL, count)


def keys(seed, n):
    return r.split(r.PRNGKey(seed), n)
