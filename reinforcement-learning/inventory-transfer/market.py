"""A two-tier distribution network with alternate fulfillment lanes. CUDA required."""

from typing import NamedTuple

import design as d
import jax
import jax.numpy as j
from jax import random as r

if jax.default_backend() != "gpu":
    raise RuntimeError(
        "Select a CUDA device. CPU simulation and training are disabled."
    )


class Network(NamedTuple):
    rate: jax.Array
    calendar: jax.Array
    spread: jax.Array
    surge: jax.Array
    transit: jax.Array
    delay: jax.Array
    risk: jax.Array
    rent: jax.Array
    freight: jax.Array
    routes: jax.Array
    enabled: jax.Array
    travel: jax.Array
    promise: jax.Array
    prices: jax.Array
    discount: jax.Array


class World(NamedTuple):
    net: Network
    demand: jax.Array
    lag: jax.Array


def draw(key, size, days):
    # Group the cities into two waves. Each backup can be asked once per
    # wave, so all requests within one wave can be settled in parallel.
    h = max(1, size // 2)
    n = 2 * h
    sites = (n + 1, 1)
    cells = (n, d.PRODUCTS)

    def u(i, shape, a=0.0, b=1.0):
        return r.uniform(r.fold_in(key, i), shape, minval=a, maxval=b)

    if size == 1:
        live = j.array([True, False])
    elif size == d.SMALL:
        live = j.tile(j.arange(h) < r.randint(r.fold_in(key, 0), (), 1, h + 1), 2)
    else:
        live = j.ones(n, bool)
    active = live[:, None]
    rate = u(1, cells, 4.0, 25.0) * active
    amp = u(2, cells, 0.05, 0.42)
    phase = u(3, cells, 0.0, 2 * j.pi)
    calendar = 1 + amp * j.sin((2 * j.pi / 7) * j.arange(7)[:, None, None] + phase)
    spread = u(4, cells, 0.25, 0.8)
    surge = u(5, cells, 0.02, 0.11)
    transit = r.randint(r.fold_in(key, 6), sites, 1, 4).at[0].add(1)
    delay = r.randint(r.fold_in(key, 7), sites, 1, 4)
    risk = u(8, sites, 0.04, 0.3)
    rent = u(9, (n + 1, d.PRODUCTS), 0.08, 0.66).at[0].multiply(0.26)
    freight = u(10, sites, 0.06, 0.28)
    # First group can use its paired site. The second can use any of
    # the first group's sites according to a random one-to-one matching.
    rank = j.argsort(u(11, (h,)) + 2 * (~live[:h]))
    routes = j.concatenate([j.arange(h) + h, rank])
    enabled = (live & live[routes] & (u(12, (n,)) > 0.12))[:, None]
    travel = r.randint(r.fold_in(key, 13), (n, 1), 2, 5)
    promise = r.randint(r.fold_in(key, 14), (n, 1), 1, 5)
    prices = j.stack((u(15, (), 2.0, 5.0), u(16, (), 3.0, 15.0), u(17, (), 0.12, 0.36)))
    net = Network(
        rate,
        calendar,
        spread,
        surge,
        transit,
        delay,
        risk,
        rent,
        freight,
        routes,
        enabled,
        travel,
        promise,
        prices,
        (j.arange(7) == r.randint(r.fold_in(key, 22), (), 0, 7))
        * u(23, (), 0.18, 0.43),
    )
    # Independent fluctuations plus occasionally tripled demand. The divisor
    # keeps rate equal to the weekly mean before randomized integer rounding.
    shape = (days, *cells)
    units = rate * calendar[j.arange(days) % 7] * (1 + spread * u(18, shape, -1.0, 1.0))
    units *= j.where(u(19, shape) < surge, 3.0, 1.0) / (1 + 2 * surge)
    demand = j.floor(units + u(20, shape))
    lag = transit + delay * (u(21, (days, *sites)) < risk)
    return World(net, demand, lag)


def batch(key, size, days, b):
    return jax.vmap(lambda k: draw(k, size, days))(r.split(key, b))


def quantities(net):
    # Daily demand forecast, lead + review period, uncertainty over that window.
    m = net.rate
    v = (
        m**2
        * ((1 + net.spread**2 / 3) * (1 + 8 * net.surge) / (1 + 2 * net.surge) ** 2 - 1)
        + 1 / 6
    )
    mu = j.concatenate([m.sum(0, keepdims=True), m])
    v = j.concatenate([(v * (m > 0)).sum(0, keepdims=True), v * (m > 0)])
    lead = net.transit + net.risk * net.delay + 1
    variance = net.risk * (1 - net.risk) * net.delay**2
    return mu, lead, j.sqrt(lead * v + variance * mu**2)


def base(net, z):
    mu, lead, vol = quantities(net)
    safety = j.where(j.arange(len(mu))[:, None] == 0, z[0], z[1])
    # Conventional option with larger buffers for a site with no fallback
    # and smaller ones when an alternate can meet its promise.
    adjustment = j.where(
        ~net.enabled, 1.0, j.where(net.travel <= net.promise, -1.0, 0.0)
    )
    safety = safety.at[1:].add(z[3] * adjustment)
    return schedule(net, mu, mu * lead + safety * vol, z[2])


def schedule(net, mu, level, extra):
    forecast = net.rate * net.calendar
    volume = j.concatenate([forecast.sum(1, keepdims=True), forecast], axis=1)
    targets = level + 0.6 * (volume - mu)
    orders = (net.discount > 0)[:, None] * mu[0] * extra
    return targets.at[:, 0].add(orders)


def start(net):
    mu, lead, _ = quantities(net)
    # Common opening inventory. No free stock chosen by a policy.
    return mu * lead, j.zeros((*mu.shape, 7), j.float32)


def move(net, state, level, request, lag, day):
    shelf, road = state
    free = shelf + road[..., 0]
    need = jax.nn.relu(level - shelf - road.sum(-1))
    purchase = need[0]
    asked = need[1:].sum(0)
    ratio = j.where(asked > free[0], jax.nn.relu(free[0]) / (asked + 1e-6), 1.0)
    load = need[1:] * ratio
    remaining = free[0] - load.sum(0)
    shipped = j.concatenate([purchase[None, :], load])
    incoming = jax.nn.one_hot(lag - 1, 7) * shipped[..., None]
    future = j.concatenate([road[..., 1:], j.zeros_like(road[..., :1])], -1) + incoming
    h = len(request) // 2
    a, b = j.split(free[1:], 2)
    x, y = j.split(request, 2)
    i = net.routes[h:]
    # Group A uses its own shelf and then B. Group B sees the depleted
    # shelf before it can call on an alternate A location.
    miss_a = jax.nn.relu(x - a)
    extra_a = j.minimum(miss_a, b) * net.enabled[:h]
    a = jax.nn.relu(a - x)
    b = b - extra_a
    miss_b = jax.nn.relu(y - b)
    extra_b = j.minimum(miss_b, a[i]) * net.enabled[h:]
    b = jax.nn.relu(b - y)
    a = a.at[i].add(-extra_b)
    shelf = j.concatenate([remaining[None, :], a, b])
    fallback = j.concatenate([extra_a, extra_b])
    short = j.concatenate([miss_a, miss_b]) - fallback
    overdue = fallback * (net.travel > net.promise)
    bought = purchase.sum()
    price, fee, truck = net.prices
    spend = price * (1 - net.discount[day % 7]) * bought + fee * (
        1 - j.exp(-4 * bought)
    )
    carrying = (net.rent * shelf).sum()
    last = (request - short + fallback * (net.travel - 1)).sum()
    shipping = (shipped * net.freight).sum() + truck * last
    row = j.stack(
        [
            request.sum(),
            short.sum(),
            overdue.sum(),
            (request > 0).sum(),
            (short > 1e-4).sum(),
            spend,
            carrying,
            shipping,
            bought,
            (request - short).sum(),
            fallback.sum(),
            shelf.sum(),
        ]
    )
    return (shelf, future), row


def history(world, levels):
    def advance(state, items):
        t, orders, lag = items
        return move(world.net, state, levels[t % 7], orders, lag, t)

    return jax.lax.scan(
        advance,
        start(world.net),
        (j.arange(len(world.demand)), world.demand, world.lag),
    )


def score(world, levels):
    _, daily = history(world, levels)
    return daily[d.BURN :].sum(0)
