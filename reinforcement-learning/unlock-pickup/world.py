"""XLand-MiniGrid on GPU. Stock resets, actions and observations, plus two pickup drills."""

import hashlib
import json
import time
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np

if jax.default_backend() != "gpu":
    raise RuntimeError("This study requires a GPU. CPU training is disabled.")

from xminigrid.core.actions import take_action
from xminigrid.core.constants import TILES_REGISTRY as T
from xminigrid.core.constants import Colors, Tiles
from xminigrid.core.grid import room, sample_coordinates, sample_direction
from xminigrid.core.observation import transparent_field_of_view
from xminigrid.envs.minigrid.empty import EmptyRandom
from xminigrid.envs.minigrid.unlock import Unlock
from xminigrid.envs.minigrid.unlockpickup import UnlockPickUp
from xminigrid.types import AgentState

NAV, KEY, COLLECT, EXCHANGE, TARGET = range(5)
TASKS = ("navigate", "unlock", "collect", "exchange", "target")
LIMITS = (144, 288, 144, 144, 288)
TRAIN_N = (44, 8192, 8192, 8192, 32768)
TEST_N = (16, 512, 512, 512, 512)
VALID_N = 128
R = jax.random
tree = jax.tree


class Board(NamedTuple):
    grid: jax.Array
    agent: AgentState
    goal: jax.Array
    task: jax.Array
    age: jax.Array


def to_dict(b):
    return {
        "grid": b.grid,
        "pos": b.agent.position,
        "direction": b.agent.direction,
        "pocket": b.agent.pocket,
        "goal": b.goal,
        "task": b.task,
        "age": b.age,
    }


def from_dict(d):
    return Board(
        d["grid"],
        AgentState(d["pos"], d["direction"], d["pocket"]),
        d["goal"],
        d["task"],
        d["age"],
    )


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def save_json(file, obj):
    path = Path(file)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def subset(b, ids):
    return tree.map(lambda t: t[ids], b)


def combine(items):
    return tree.map(lambda *v: j.concatenate(v), *items)


def where(mask, yes, no):
    return tree.map(
        lambda a, b: j.where(
            mask.reshape((*mask.shape,) + (1,) * (a.ndim - mask.ndim)), a, b
        ),
        yes,
        no,
    )


def generate(task, key):
    if task in (NAV, KEY, TARGET):
        env = {NAV: EmptyRandom, KEY: Unlock, TARGET: UnlockPickUp}[task]()
        params = env.default_params(height=6, width=6 if task == NAV else 11)
        ts = env.reset(params, key)
        st = ts.state
        grid, agent, goal = st.grid, st.agent, st.goal_encoding[1:3]
    else:
        a, b, c, d = R.split(key, 4)
        grid = room(6, 6)
        p, o = sample_coordinates(a, grid, 2)
        kinds = j.array(
            [Tiles.BALL, Tiles.SQUARE, Tiles.PYRAMID, Tiles.STAR, Tiles.HEX]
        )
        kind = R.randint(b, (), 0, len(kinds))
        color = R.randint(c, (), 1, 7)
        goal = T[kinds[kind], color]
        grid = grid.at[o[0], o[1]].set(goal)
        # Same visible reset as Collect. The extra object has a different shape.
        agent = AgentState(position=p, direction=sample_direction(d))
        if task == EXCHANGE:
            agent = agent.replace(pocket=T[kinds[(kind + 1) % len(kinds)], Colors.GREY])
    if grid.shape[1] == 6:
        grid = j.pad(grid, ((0, 0), (0, 5), (0, 0)))
    return Board(grid, agent, goal, j.int32(task), j.int32(0))


def observe_one(b):
    return transparent_field_of_view(b.grid, b.agent, 7, 7)


observe = jax.vmap(observe_one)


def step_one(b, action):
    # All five tasks have an empty rule. Specialize their three goal predicates.
    grid, agent, pos = take_action(b.grid, b.agent, action)
    tile = grid[pos[0], pos[1]]
    got = j.all(agent.pocket == b.goal) & (action == 3)
    opened = (action == 5) & (tile[0] == Tiles.DOOR_OPEN)
    walked = (action == 0) & (tile[0] == Tiles.GOAL)
    hit = j.where(b.task == NAV, walked, j.where(b.task == KEY, opened, got))
    age = b.age + 1
    limit = j.array(LIMITS)[b.task]
    done = hit | (age == limit)
    reward = j.where(hit, 1.0 - 0.9 * (age / limit), 0.0)
    return Board(grid, agent, b.goal, b.task, age), reward, done, opened


step = jax.vmap(step_one)


def sample(bank, tasks, uniforms):
    starts = j.array([0, *np.cumsum(TRAIN_N)[:-1]], j.int32)[tasks]
    size = j.array(TRAIN_N)[tasks]
    return subset(bank, starts + (uniforms * size).astype(j.int32))


def map_indices(d):
    # Deduplicate actual colored layouts and starting poses, including rotation.
    parts = [
        d[name].reshape(len(d["age"]), -1).astype(np.uint8)
        for name in ("grid", "pos", "direction", "pocket")
    ]
    raw = np.ascontiguousarray(np.concatenate(parts, axis=1))
    return np.sort(
        np.unique(
            raw.view(np.dtype((np.void, raw.shape[1]))).ravel(), return_index=True
        )[1]
    )


def make_bank(out):
    out.mkdir(exist_ok=True, parents=True)
    meta = out / "maps.json"
    if meta.exists():
        assert read(meta)["sha256"] == digest(out / "maps.npz")
        return
    begin = time.perf_counter()
    arrays = {}
    for task, name in enumerate(TASKS):
        ntrain, ntest = TRAIN_N[task], TEST_N[task]
        nval = VALID_N if task == TARGET else 0
        n = ntrain + ntest + nval
        count = (2048, 32768, 16384, 16384, 40960)[task]
        seed = 732500 + (COLLECT if task == EXCHANGE else task)
        batch = jax.jit(jax.vmap(lambda k, task=task: generate(task, k)))(
            R.split(R.PRNGKey(seed), count)
        )
        d = jax.device_get(to_dict(batch))
        ids = map_indices(d)[:n]
        assert len(ids) == n, (name, len(ids), n)
        for field, arr in d.items():
            arrays[name + "_" + field] = arr[ids]
        print("Maps", name, ntrain, nval, ntest, flush=True)
    for key in ("grid", "direction", "pos", "goal"):
        assert np.array_equal(arrays["collect_" + key], arrays["exchange_" + key])
    np.savez(out / "maps.npz", **arrays)
    save_json(
        meta,
        {
            "sha256": digest(out / "maps.npz"),
            "seconds": time.perf_counter() - begin,
            "train": TRAIN_N,
            "test": TEST_N,
            "validation": VALID_N,
            "order": TASKS,
            "device": str(jax.devices()[0]),
        },
    )


def banks(folder):
    assert read(folder / "maps.json")["sha256"] == digest(folder / "maps.npz")
    train, test = [], []
    with np.load(folder / "maps.npz", allow_pickle=False) as arrays:
        for task, name in enumerate(TASKS):
            board = from_dict(
                {
                    k.removeprefix(name + "_"): jax.device_put(arrays[k])
                    for k in arrays.files
                    if k.startswith(name + "_")
                }
            )
            train.append(subset(board, slice(0, TRAIN_N[task])))
            test.append(subset(board, slice(-TEST_N[task], None)))
            if task == TARGET:
                val = subset(board, slice(TRAIN_N[task], -TEST_N[task]))
    return combine(train), val, test


def scripted(task):
    # Deterministic fixtures use the same tile registry, rules and observations.
    b = generate(task, R.PRNGKey(913))
    g = room(6, 11)
    g = g.at[:, 5].set(T[Tiles.WALL, Colors.GREY])
    a = AgentState(position=j.array([2, 2]), direction=j.int32(1))
    goal = T[Tiles.BALL, Colors.GREEN]
    if task in (TARGET, KEY):
        g = (
            g.at[2, 3]
            .set(T[Tiles.KEY, Colors.RED])
            .at[2, 5]
            .set(T[Tiles.DOOR_LOCKED, Colors.RED])
        )
        if task == TARGET:
            g = g.at[2, 7].set(goal)
    elif task == NAV:
        goal = T[Tiles.GOAL, Colors.GREEN]
        g = g.at[2, 3].set(goal)
    else:
        g = g.at[2, 3].set(goal)
        if task == EXCHANGE:
            a = a.replace(pocket=T[Tiles.SQUARE, Colors.GREY])
    return b._replace(grid=g, agent=a, goal=goal)


def sanity(out):
    t = time.perf_counter()
    traces = (
        [0],
        [3, 0, 0, 5],
        [3],
        [3, 1, 4, 2, 3],
        [3, 0, 0, 5, 0, 0, 3, 1, 4, 2, 3],
    )

    @jax.jit
    def run():
        bs = tree.map(lambda *x: j.stack(x), *(scripted(i) for i in range(5)))
        act = j.array([list(s) + [1] * (11 - len(s)) for s in traces]).T

        def f(b, a):
            nb, r, d, _ = step(b, a)
            return nb, (r, d, nb.agent.pocket, observe(nb))

        return jax.lax.scan(f, bs, act)[1]

    r, done, pocket, obs = jax.device_get(run())
    for i, tr in enumerate(traces):
        k = len(tr) - 1
        assert not done[:k, i].any() and done[k, i]
        assert np.isclose(r[k, i], 1 - 0.9 * len(tr) / LIMITS[i])
    assert (
        pocket[3, TARGET, 0] == Tiles.KEY
        and pocket[6, TARGET, 0] == Tiles.KEY
        and r[6, TARGET] == 0
    )
    assert pocket[8, TARGET, 0] == Tiles.EMPTY and pocket[10, TARGET, 0] == Tiles.BALL
    assert obs.shape == (11, 5, 7, 7, 2)
    print("Scripted tests passed", flush=True)

    # Compare vectorized stepping with the full upstream task, including rewards.
    def compare(key):
        env = UnlockPickUp()
        p = env.default_params()
        s = env.reset(p, key)
        b = generate(TARGET, key)

        def f(state, a):
            ts, board = state
            ref = env.step(p, ts, a)
            nxt, r, d, _ = step_one(board, a)
            same = (
                j.all(ref.observation == observe_one(nxt))
                & j.all(ref.state.grid == nxt.grid)
                & j.all(ref.state.agent.position == nxt.agent.position)
                & j.all(ref.state.agent.pocket == nxt.agent.pocket)
                & (ref.state.agent.direction == nxt.agent.direction)
                & (ref.last() == d)
                & (j.abs(ref.reward - r) < 1e-6)
            )
            return (ref, nxt), same

        return jax.lax.scan(f, (s, b), R.randint(R.fold_in(key, 17), (288,), 0, 6))[1]

    ok = jax.jit(jax.vmap(compare))(R.split(R.PRNGKey(2221), 64))
    assert bool(j.all(ok))
    info = {
        "gpu": jax.devices()[0].device_kind,
        "jax": jax.__version__,
        "checks": int(ok.size),
        "scripts": [list(s) for s in traces],
        "seconds": time.perf_counter() - t,
    }
    save_json(out / "sanity.json", info)
    print("Matched upstream", info, flush=True)


if __name__ == "__main__":
    out = Path("runs/maps")
    out.mkdir(exist_ok=True, parents=True)
    print("GPU", jax.devices(), flush=True)
    sanity(out)
    make_bank(out)
    train, val, test = banks(out)
    print(
        "Verified train/val/test",
        train.age.shape,
        val.age.shape,
        [b.age.shape for b in test],
    )
