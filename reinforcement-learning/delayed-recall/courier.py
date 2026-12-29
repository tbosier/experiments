"""Courier game and policies. All environment sampling and policy operations require CUDA."""

from typing import NamedTuple

import jax
import jax.numpy as j
import optax
from pilot import gru as recurrent_cell
from settings import BATCH, EPOCHS, HEADS, LR, D, N
from world import R

if jax.default_backend() != "gpu":
    raise RuntimeError("This benchmark requires a GPU")


# A note is a byte in 0..15 encoding customer and code. A route signal is
# 16..19 and a query is 20..23. No answer is included in the query.
def describe(token):
    role = j.where(token < 16, 0, j.where(token < 20, 1, 2))
    key = j.where(role == 0, token // 4, token - 20)
    customer = jax.nn.one_hot(key, N)
    val = jax.nn.one_hot(j.where(role == 0, token % 4, -1), N)
    gate = jax.nn.one_hot(token - 16, N)
    return j.concatenate([jax.nn.one_hot(role, 3), customer, val, gate], -1)


FEATURES = describe(j.arange(24))
OPT = optax.chain(optax.clip_by_global_norm(0.5), optax.scale_by_adam(eps=1e-5))


class Game(NamedTuple):
    notes: jax.Array
    road: jax.Array
    customer: jax.Array
    answer: jax.Array


def draw(key, batch, gap):
    a, b, c, d = R.split(key, 4)
    tags = R.permutation(
        a, j.broadcast_to(j.arange(N), (batch, N)), axis=1, independent=True
    )
    codes = R.randint(b, (batch, N), 0, N)
    customer = R.randint(c, (batch,), 0, N)
    road = R.randint(d, (batch, gap), 0, N)
    answer = codes[j.arange(batch), customer]
    notes = tags * N + j.take_along_axis(codes, tags, axis=1)
    return Game(
        notes.astype(j.uint8), road.astype(j.uint8), customer.astype(j.uint8), answer
    )


def observations(g):
    return j.concatenate([g.notes, 16 + g.road, 20 + g.customer[:, None]], axis=1)


def feedback(g, actions):
    hit = actions[:, :-1] == g.road
    delivered = actions[:, -1] == g.answer
    return j.concatenate([0.04 * hit, delivered[:, None].astype(j.float32)], axis=1)


def init(key, arm):
    def w(idx, n, m, scale=1.0):
        return R.normal(R.fold_in(key, idx), (n, m)) * (scale / n**0.5)

    params = {
        "embed": w(0, 15, D, 2.0),
        "bias": j.zeros(D),
        "out": w(1, D, N + 1, 0.15),
        "base": j.zeros(N + 1),
    }
    if arm in ("gru", "slow"):
        # Same cell as the preceding skill-growth study. Give one control
        # longer initial retention without changing its size or update rule.
        bias = j.zeros(3 * D)
        if arm == "slow":
            bias = bias.at[D : 2 * D].set(j.linspace(0.0, j.log(100.0), D))
        params.update(gx=w(2, D, 3 * D), gh=w(3, D, 3 * D), gb=bias)
    else:
        params.update(
            qkv=w(2, D, 3 * D),
            mix=w(3, D, D),
            f1=w(4, D, D),
            f2=w(5, D, D),
            bqkv=j.zeros(3 * D),
            bm=j.zeros(D),
            b1=j.zeros(D),
            b2=j.zeros(D),
        )
    return params


def norm(x):
    delta = x - x.mean(-1, keepdims=True)
    return delta * jax.lax.rsqrt(j.mean(delta * delta, -1, keepdims=True) + 1e-5)


def embed(p, tokens):
    table = j.tanh(FEATURES @ p["embed"] + p["bias"])
    return table[tokens]


def heads(p, x):
    out = norm(x) @ p["out"] + p["base"]
    return out[..., :N], out[..., N]


def gru_all(p, x):
    inp = (x @ p["gx"] + p["gb"]).swapaxes(0, 1)
    initial = j.zeros((x.shape[0], D))

    def cell(h, t):
        return recurrent_cell(p, h, (t, j.array(False)))

    return jax.lax.scan(cell, initial, inp)[1].swapaxes(0, 1)


def project(p, x):
    a = norm(x) @ p["qkv"] + p["bqkv"]
    q, k, v = j.split(a, 3, axis=-1)
    return [
        t.reshape(*x.shape[:2], HEADS, D // HEADS).swapaxes(1, 2) for t in (q, k, v)
    ]


def output(p, x, read):
    h = x + read.swapaxes(1, 2).reshape(x.shape) @ p["mix"] + p["bm"]
    return h + jax.nn.gelu(norm(h) @ p["f1"] + p["b1"]) @ p["f2"] + p["b2"]


def transformer(p, x, notes_only, query_only):
    # One causal layer. Records are read-only inputs, so no query is needed
    # at the four prefix tokens. At test time we can compute just the last row.
    q, k, v = project(p, x)
    offset = x.shape[1] - 1 if query_only else N
    q = q[:, :, offset:] * (D // HEADS) ** -0.5
    if notes_only:
        # Four raw notes plus the current token. Learned content lookup,
        # no programmed address match, value copy or delivery rule.
        sim = q @ k[:, :, :N].swapaxes(-1, -2)
        own = (q * k[:, :, offset:]).sum(-1, keepdims=True)
        weights = jax.nn.softmax(j.concatenate([sim, own], -1), -1)
        read = weights[..., :N] @ v[:, :, :N] + weights[..., N:] * v[:, :, offset:]
    else:
        sim = q @ k.swapaxes(-1, -2)
        allowed = j.arange(x.shape[1])[None, :] <= j.arange(offset, x.shape[1])[:, None]
        weights = jax.nn.softmax(j.where(allowed, sim, -j.inf), -1)
        read = weights @ v
    return output(p, x[:, offset:], read), weights


def forward(p, tokens, arm, query_only=False):
    x = embed(p, tokens)
    if arm in ("gru", "slow"):
        y = gru_all(p, x)
        return heads(p, y[:, -1:] if query_only else y[:, N:])
    y, _ = transformer(p, x, arm == "notes", query_only)
    return heads(p, y)


def logp(logits, action):
    lp = jax.nn.log_softmax(logits, -1)
    return j.take_along_axis(lp, action[..., None], -1)[..., 0], -(j.exp(lp) * lp).sum(
        -1
    )


def gae(reward, v):
    # Every game ends on its final answer. All advantage targets are frozen
    # before the four PPO passes over the complete untruncated histories.
    following = j.pad(v[:, 1:], ((0, 0), (0, 1)))
    deltas = reward + 0.99 * following - v

    def step(a, delta):
        nxt = delta + 0.99 * 0.95 * a
        return nxt, nxt

    return jax.lax.scan(step, j.zeros_like(v[:, 0]), deltas.T, reverse=True)[1].T


def objective(p, arm, tokens, actions, old_lp, adv, returns):
    logits, v = forward(p, tokens, arm)
    lp, entropy = logp(logits, actions)
    ratio = j.exp(lp - old_lp)
    policy = -j.minimum(adv * ratio, adv * j.clip(ratio, 0.8, 1.2))
    losses = policy + 0.25 * j.square(v - returns) - 0.01 * entropy
    # Equal weight for the road and the delivery regardless of road length.
    return 0.5 * (losses[:, :-1].mean() + losses[:, -1].mean())


def update(state, key, arm, gap, rate):
    p, opt = state
    key_game, key_noise = R.split(key)
    g = draw(key_game, BATCH, gap)
    tokens = observations(g)
    logits, v = forward(p, tokens, arm)
    actions = j.argmax(logits + R.gumbel(key_noise, logits.shape), -1)
    old_lp = logp(logits, actions)[0]
    rewards = feedback(g, actions)
    adv = gae(rewards, v)
    returns = adv + v
    adv = (adv - adv.mean(0, keepdims=True)) / (adv.std(0, keepdims=True) + 1e-6)

    def epoch(state, _):
        p, opt = state
        loss, grad = jax.value_and_grad(objective)(
            p, arm, tokens, actions, old_lp, adv, returns
        )
        delta, opt = OPT.update(grad, opt, p)
        p = jax.tree.map(lambda x, u: x - LR * rate * u, p, delta)
        return (p, opt), loss

    new, losses = jax.lax.scan(epoch, (p, opt), None, length=EPOCHS)
    return new, j.stack(
        [rewards[:, -1].mean(), rewards[:, :-1].mean() / 0.04, losses.mean()]
    )


def block(state, keys, rates, arm, gap):
    def step(state, x):
        keys, rate = x
        return jax.vmap(lambda s, k: update(s, k, arm, gap, rate))(state, keys)

    return jax.lax.scan(step, state, (keys, rates))
