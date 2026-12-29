"""Recurrent PPO. A batch axis indexes policies with independent gradients and Adam state."""

from typing import NamedTuple

import jax
import jax.numpy as j
import optax
import world as w
from world import R, tree

LANES = 128
HORIZON = 64
CHUNK = 16
EPOCHS = 4
MINIS = 2
H = 64
BUDGET = 512
LESSONS = 128
INTERVAL = 32
ACTIONS = HORIZON * LANES
GAMMA = 0.995
LAMBDA = 0.97
LR = 0.001
ENTROPY = 0.01
OPT = optax.chain(optax.clip_by_global_norm(0.5), optax.scale_by_adam(eps=1e-5))
ARMS = ("scratch", "movement", "key", "empty", "full", "joint", "reset")
MIX = (
    (0, 0, 0, 0, 128),
    (128, 0, 0, 0, 0),
    (0, 128, 0, 0, 0),
    (0, 64, 64, 0, 0),
    (0, 64, 32, 32, 0),
    (0, 16, 8, 8, 96),
    (0, 64, 32, 32, 0),
)


def assignments(arm):
    if arm == "restart":
        arm = "scratch"
    return [i for i, n in enumerate(MIX[ARMS.index(arm)]) for _ in range(n)]


def init(key):
    keys = iter(R.split(key, 10))

    def mat(a, b, s=1.0):
        return R.normal(next(keys), (a, b)) * (s / a**0.5)

    return {
        "tile": mat(13, 8, 1.2),
        "color": mat(12, 8, 0.25),
        "conv": mat(32, 8, 1.4),
        "bc": j.zeros(8),
        "inw": mat(36 * 8 + 8, H, 1.5),
        "bi": j.zeros(H),
        "gx": mat(H, 3 * H),
        "gh": mat(H, 3 * H),
        "gb": j.zeros(3 * H),
        "action": mat(H, 6, 0.025),
        "ba": j.zeros(6),
        "value": mat(H, 1, 0.6),
        "bv": j.zeros(1),
    }


def encode(p, obs, prev, reward):
    # Exact 2x2 valid convolution as four gathered patches and a shared matrix.
    x = p["tile"][obs[..., 0]] + p["color"][obs[..., 1]]
    patch = j.concatenate(
        [x[..., r : r + 6, c : c + 6, :] for r in range(2) for c in range(2)], axis=-1
    )
    image = jax.nn.relu(patch @ p["conv"] + p["bc"])
    inputs = j.concatenate(
        [image.reshape((*prev.shape, -1)), jax.nn.one_hot(prev, 7), reward[..., None]],
        -1,
    )
    return j.tanh(inputs @ p["inw"] + p["bi"])


def gru(p, h, inputs):
    x, reset = inputs
    old = j.where(reset[..., None], 0.0, h)
    xr, xz, xn = j.split(x, 3, -1)
    hr, hz, hn = j.split(old @ p["gh"], 3, -1)
    r = jax.nn.sigmoid(xr + hr)
    z = jax.nn.sigmoid(xz + hz)
    new = (1 - z) * j.tanh(xn + r * hn) + z * old
    return new, new


def heads(p, h):
    return h @ p["action"] + p["ba"], (h @ p["value"] + p["bv"])[..., 0]


def act(p, h, obs, prev, reward):
    x = encode(p, obs, prev, reward) @ p["gx"] + p["gb"]
    h, _ = gru(p, h, (x, prev == 6))
    return h, *heads(p, h)


def sequence(p, h, obs, prev, reward):
    x = encode(p, obs, prev, reward) @ p["gx"] + p["gb"]
    _, hs = jax.lax.scan(lambda state, t: gru(p, state, t), h, (x, prev == 6))
    return heads(p, hs)


class Carry(NamedTuple):
    board: w.Board
    h: jax.Array
    prev: jax.Array
    reward: jax.Array


class Train(NamedTuple):
    params: dict
    opt: tuple
    carry: Carry
    rng: jax.Array


class Samples(NamedTuple):
    obs: jax.Array
    prev: jax.Array
    reward: jax.Array
    h: jax.Array
    action: jax.Array
    v: jax.Array
    lp: jax.Array
    earned: jax.Array
    done: jax.Array


def blank(board):
    n = board.age.shape[0]
    return Carry(board, j.zeros((n, H)), j.full(n, 6, j.int32), j.zeros(n))


def start(p, rng, bank, tasks, env=w):
    rng, k = R.split(rng)
    return Train(
        p, OPT.init(p), blank(env.sample(bank, tasks, R.uniform(k, (LANES,)))), rng
    )


def probs(logits, a):
    lp = jax.nn.log_softmax(logits)
    return j.take_along_axis(lp, a[..., None], axis=-1)[..., 0], -(j.exp(lp) * lp).sum(
        -1
    )


def rollout(p, carry, bank, key, env=w):
    g, u = R.split(key)
    noise = R.gumbel(g, (HORIZON, LANES, 6))
    draws = R.uniform(u, (HORIZON, LANES))

    def play(c, t):
        gumbel, unif = t
        obs = env.observe(c.board)
        h, logits, val = act(p, c.h, obs, c.prev, c.reward)
        a = j.argmax(logits + gumbel, -1).astype(j.int32)
        lp, _ = probs(logits, a)
        nxt, r, done, _ = env.step(c.board, a)
        b = w.where(done, env.sample(bank, c.board.task, unif), nxt)
        nc = Carry(
            b,
            j.where(done[:, None], 0.0, h),
            j.where(done, 6, a),
            j.where(done, 0.0, r),
        )
        return nc, Samples(obs, c.prev, c.reward, c.h, a, val, lp, r, done)

    last, buf = jax.lax.scan(play, carry, (noise, draws))
    _, _, end = act(p, last.h, env.observe(last.board), last.prev, last.reward)

    def gae(acc, trans):
        adv, v = acc
        earned, done, value = trans
        disc = GAMMA * (1.0 - done)
        td = earned + disc * v - value
        adv = td + disc * LAMBDA * adv
        return (adv, value), adv

    _, advs = jax.lax.scan(
        gae, (j.zeros_like(end), end), (buf.earned, buf.done, buf.v), reverse=True
    )
    returns = advs + buf.v
    advs = (advs - advs.mean()) / (advs.std() + 1e-8)
    return last, (buf, advs, returns)


def loss(p, h, obs, prev, reward, action, v, lp, adv, ret):
    logits, val = sequence(p, h, obs, prev, reward)
    logp, entropy = probs(logits, action)
    ratio = j.exp(logp - lp)
    pi = -j.minimum(ratio * adv, j.clip(ratio, 0.8, 1.2) * adv).mean()
    vclip = v + j.clip(val - v, -0.2, 0.2)
    vf = 0.5 * j.maximum(j.square(val - ret), j.square(vclip - ret)).mean()
    return pi + 0.5 * vf - ENTROPY * entropy.mean()


def learn(state, lr, bank, env=w):
    key, k1, k2 = R.split(state.rng, 3)
    carry, (buf, adv, ret) = rollout(state.params, state.carry, bank, k1, env)

    def chunk(x):
        return (
            x.reshape((HORIZON // CHUNK, CHUNK, LANES, *x.shape[2:]))
            .swapaxes(1, 2)
            .reshape((-1, CHUNK, *x.shape[2:]))
        )

    inputs = tree.map(
        chunk, (buf.obs, buf.prev, buf.reward, buf.action, buf.v, buf.lp, adv, ret)
    )
    starts = chunk(buf.h)[:, 0]
    shuf = jax.vmap(lambda k: R.permutation(k, len(starts)))(
        R.split(k2, EPOCHS)
    ).reshape(EPOCHS * MINIS, -1)

    def minibatch(carry, idx):
        p, opt = carry
        x = tree.map(lambda t: t[idx].swapaxes(0, 1), inputs)
        val, grads = jax.value_and_grad(loss)(p, starts[idx], *x)
        upd, opt = OPT.update(grads, opt, p)
        p = tree.map(lambda t, d: t - lr * d, p, upd)
        return (p, opt), val

    (p, opt), ls = jax.lax.scan(minibatch, (state.params, state.opt), shuf)
    metrics = j.stack(
        [buf.done.sum(), (buf.earned > 0).sum(), buf.earned.sum(), ls.mean()]
    )
    return Train(p, opt, carry, key), metrics


def train_block(states, bank, rates, env=w):
    def body(s, r):
        return jax.vmap(lambda a, b: learn(a, b, bank, env))(s, r)

    return jax.lax.scan(body, states, rates)


def rates(arms, step, count):
    steps = j.arange(step, step + count)[:, None]
    stages = j.array([a not in ("scratch", "joint") for a in arms])[None, :]
    fraction = j.where(
        stages,
        j.where(
            steps < LESSONS, steps / LESSONS, (steps - LESSONS) / (BUDGET - LESSONS)
        ),
        steps / BUDGET,
    )
    return LR * (1 - 0.88 * fraction)


def initialize(seeds, arms, bank, transfer=None):
    keys = jax.vmap(R.PRNGKey)(j.array(seeds))
    params = jax.vmap(init)(keys) if transfer is None else transfer
    tasks = j.array([assignments(a) for a in arms], j.int32)
    rng = jax.vmap(lambda k: R.fold_in(k, 91 if transfer is None else 92))(keys)
    return jax.vmap(start, in_axes=(0, 0, None, 0))(params, rng, bank, tasks)


def update_part(states, arms, seeds, bank):
    # Continue joint and scratch uninterrupted, reset optimizer and episodes for the others.
    new = initialize(seeds, ["scratch"] * len(arms), bank, states.params)
    mask = j.array([a not in ("scratch", "joint") for a in arms])
    return w.where(mask, new, states)
