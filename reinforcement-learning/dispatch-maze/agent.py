"""End-to-end PPO with a differentiable connection between a note reader and a navigator."""

from typing import NamedTuple

import courier
import depot as e
import jax
import jax.numpy as j
import optax
import protocol as d
import world as w
from world import R

D = 64
OPT = optax.chain(optax.clip_by_global_norm(0.5), optax.scale_by_adam(eps=1e-5))
# Canonical customer order. The single-layer attention reader is invariant to note order.
BOOKS = j.concatenate(
    [
        j.broadcast_to((4 * j.arange(4) + e.PERM)[:, None, :], (24, 4, 4)),
        j.broadcast_to(20 + j.arange(4)[None, :, None], (24, 4, 1)),
    ],
    -1,
).reshape(96, 5)


def table(reader):
    # Exactly 24 possible note sets and four questions. Cache all 96 forward
    # passes for this parameter version, keeping gradients through the lookup.
    logits, _ = courier.forward(reader, BOOKS, "notes", True)
    return jax.nn.softmax(logits[:, 0], -1).reshape(24, 4, 4)


def init(key, reader):
    def weight(i, a, b, scale=1.0):
        return R.normal(R.fold_in(key, i), (a, b)) * scale / j.sqrt(float(a))

    return {
        "reader": reader,
        "w": j.concatenate([weight(1, 22, D, 1.5), weight(4, 7, D, 0.3)]),
        "b": j.zeros(D),
        "v": weight(2, D, D, 1.5),
        "c": j.zeros(D),
        "out": weight(3, D, 5, 0.05),
        "base": j.zeros(5),
    }


def features(m, r, weights, mode):
    name, site, need = e.objective(m, r, mode)
    # Only the introductory task exposes the true dock number.
    pick = j.where(
        mode == d.LESSON, jax.nn.one_hot(e.PERM[m.book, name], 4), weights[m.book, name]
    )
    delta = m.docks - r.pos[..., None, :]
    walls = j.stack([j.broadcast_to(j.array([2, 6]), m.gates.shape), m.gates], -1)
    door = walls - r.pos[..., None, :]
    rel = m.docks[..., 0, None] - walls[..., None, :, 0]
    docks = j.concatenate([delta / 8, j.sign(delta), j.sign(rel)], -1)
    target = (pick[..., None] * docks).sum(-2)
    move = e.allowed(r.pos[..., None, :] + e.MOVE, m.gates[..., None, :])
    local = j.concatenate([door / 8, j.sign(door)], -1).reshape(*door.shape[:-2], 8)
    supply = site - r.pos
    pickup = j.concatenate(
        [
            supply / 8,
            j.sign(supply),
            j.sign(site[..., 0, None] - walls[..., :, 0]),
            need[..., None],
        ],
        -1,
    )
    return j.concatenate(
        [
            target,
            local,
            (r.pos - 4) / 4,
            (m.gates - 4) / 4,
            move.astype(j.float32),
            j.where(mode >= d.FREIGHT, pickup, 0.0),
        ],
        -1,
    )


def act(p, weights, m, r, mode):
    x = features(m, r, weights, mode)
    h = j.tanh(x @ p["w"] + p["b"])
    y = j.tanh(h @ p["v"] + p["c"]) @ p["out"] + p["base"]
    return y[..., :4], y[..., 4]


class State(NamedTuple):
    params: dict
    opt: tuple
    runner: e.Runner
    key: jax.Array


def start(params, key, bank):
    a, b = R.split(key)
    return State(
        params, OPT.init(params), e.reset(bank, R.randint(a, (d.BATCH,), 0, d.TRAIN)), b
    )


def rollout(p, r, key, bank, mode):
    a, b = R.split(key)
    noise = R.gumbel(a, (d.STEPS, d.BATCH, 4))
    ids = R.randint(b, (d.STEPS, d.BATCH), 0, d.TRAIN)
    weights = table(p["reader"])

    def one(r, x):
        m = w.subset(bank, r.which)
        logits, v = act(p, weights, m, r, mode)
        action = j.argmax(logits + x[0], -1)
        lp, _ = courier.logp(logits, action)
        nxt, reward, done, win, _ = e.step(m, r, action, mode)
        return w.where(done, e.reset(bank, x[1]), nxt), (
            r,
            action,
            lp,
            v,
            reward,
            done,
            win,
        )

    last, (r, actions, lp, v, rew, done, wins) = jax.lax.scan(one, r, (noise, ids))
    _, boot = act(p, weights, w.subset(bank, last.which), last, mode)

    def gae(s, x):
        prev, nv = s
        val, earned, end = x
        disc = 0.995 * (1.0 - end)
        advantage = earned + disc * nv - val + disc * 0.95 * prev
        return (advantage, val), advantage

    _, adv = jax.lax.scan(gae, (j.zeros_like(boot), boot), (v, rew, done), reverse=True)
    ret = adv + v
    normalized = (adv - adv.mean()) / (adv.std() + 1e-6)
    data = jax.tree.map(
        lambda x: x.reshape(d.ACTIONS, *x.shape[2:]),
        (r, actions, lp, v, normalized, ret),
    )
    return last, data, j.stack([done.sum(), wins.sum(), rew.sum()])


def loss(p, data, bank, mode):
    r, action, lp, v, adv, ret = data
    logits, value = act(p, table(p["reader"]), w.subset(bank, r.which), r, mode)
    curr, entropy = courier.logp(logits, action)
    ratio = j.exp(curr - lp)
    pi = -j.minimum(ratio * adv, j.clip(ratio, 0.8, 1.2) * adv)
    vf = j.maximum(
        j.square(value - ret), j.square(v + j.clip(value - v, -0.2, 0.2) - ret)
    )
    return (pi + 0.25 * vf - 0.01 * entropy).mean()


def learn(state, rate, bank, mode, freeze):
    key, draw, shuffle = R.split(state.key, 3)
    run, data, stats = rollout(state.params, state.runner, draw, bank, mode)
    batch = jax.vmap(lambda k: R.permutation(k, d.ACTIONS))(
        R.split(shuffle, 4)
    ).reshape(8, -1)

    def mini(carry, ix):
        p, opt = carry
        cost, grad = jax.value_and_grad(loss)(p, w.subset(data, ix), bank, mode)
        grad = {
            **grad,
            "reader": jax.tree.map(lambda x: j.where(freeze, 0.0, x), grad["reader"]),
        }
        upd, opt = OPT.update(grad, opt, p)
        new = jax.tree.map(lambda x, u: x - rate * u, p, upd)
        return (new, opt), cost

    (p, opt), ls = jax.lax.scan(mini, (state.params, state.opt), batch)
    return State(p, opt, run, key), j.concatenate([stats, ls.mean()[None]])


@jax.jit
def block(states, rates, bank, mode, freeze=False):
    def one(states, rate):
        return jax.vmap(lambda st: learn(st, rate, bank, mode, freeze))(states)

    return jax.lax.scan(one, states, rates)


def play(p, bank, noise, mode):
    weights = table(p["reader"])

    def one(carry, eps):
        r, finished, score, bumps = carry
        logits, _ = act(p, weights, bank, r, mode)
        action = j.argmax(logits + eps, -1)
        nxt, _, done, won, blocked = e.step(bank, r, action, mode)
        return (
            w.where(finished, r, nxt),
            finished | done,
            score | (won & ~finished),
            bumps + (blocked & ~finished),
        ), action

    n = len(bank.book)
    init = (
        e.reset(bank, j.arange(n)),
        j.zeros(n, bool),
        j.zeros(n, bool),
        j.zeros(n, j.int32),
    )
    (r, _, won, blocked), actions = jax.lax.scan(one, init, noise)
    stats = j.stack(
        [won, r.age, j.where(won, e.count(mode), r.stage), blocked], -1
    ).astype(j.uint8)
    return stats, actions.T.astype(j.uint8), weights


@jax.jit
def evaluate(params, bank, noise, mode):
    return jax.vmap(play, in_axes=(0, None, None, None))(params, bank, noise, mode)
