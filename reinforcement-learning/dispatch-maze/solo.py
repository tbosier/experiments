"""Single-policy training and validation stopwatch on fresh pairs."""

from pathlib import Path
from time import perf_counter as now

import agent as a
import courier as c
import depot as e
import jax
import jax.numpy as j
import numpy as np
import practice as pre
import protocol as d
import run_study as old
import settings as s
import simulate
import train
import world as w
from world import R


def student(seed, bank):
    p = pre.fresh([seed])
    reader = p["reader"]
    return (
        p,
        (reader, jax.vmap(c.OPT.init)(reader)),
        old.batches([seed], 1),
        pre.startup(p, [seed], bank, False),
    )


def prior_update(state, k, r):
    return c.block(state, k, r, "notes", s.SHORT)


def prior_check(p, x, eps):
    return old.evaluate(p, x, eps, "notes")


def run(folder):
    maps, val, test = e.maps(folder)
    root = folder / "solo"
    root.mkdir(exist_ok=True)
    vn, tn = pre.noise(d.VALID, d.VAL_NOISE), pre.noise(d.TEST, d.TEST_NOISE)
    game = c.draw(R.PRNGKey(20900 + s.SHORT), s.VALID, s.SHORT)
    obs = c.observations(game)
    noise = R.gumbel(R.PRNGKey(30900 + s.SHORT), (s.VALID, s.N))
    target = np.asarray(game.answer)
    p, reader, batches, st = student(d.PILOT[0], maps)
    rates = pre.rates(d.LIMIT)
    mode, frozen = j.int32(d.FREIGHT), j.array(False)
    jax.block_until_ready(
        (rates, st, reader, batches, val, test, obs, noise, vn, tn, mode, frozen)
    )
    t = now()
    learn = jax.jit(prior_update).lower(reader, *batches[0]).compile()
    probe = jax.jit(prior_check).lower(reader[0], obs, noise).compile()
    reader_s = now() - t
    t = now()
    update = a.block.lower(st, rates[0], maps, mode, frozen).compile()
    check = a.evaluate.lower(p, val, vn, mode).compile()
    score = a.evaluate.lower(p, test, tn, mode).compile()
    game_s = now() - t
    for _ in range(2):
        jax.block_until_ready(
            (
                learn(reader, *batches[0]),
                probe(reader[0], obs, noise),
                update(st, rates[0], maps, mode, frozen),
                check(p, val, vn, mode),
                score(p, test, tn, mode),
            )
        )
    layout = w.digest(folder / "layouts.npz")
    setup = {
        "device": jax.devices()[0].device_kind,
        "jax": jax.__version__,
        "maps": layout,
        "compile_reader_s": reader_s,
        "compile_game_s": game_s,
    }
    w.save_json(root / f"setup-{d.SOLO[0]}.json", setup)
    print(setup, flush=True)
    for seed in d.SOLO:
        out = root / str(seed)
        out.mkdir(exist_ok=True)
        meta = out / "record.json"
        if meta.exists():
            info = w.read(meta)
            assert info["maps"] == layout and info["seed"] == seed
            for name, digest in info["files"].items():
                assert w.digest(out / name) == digest
            continue
        p, reader, batches, st = student(seed, maps)
        order = ["reader", "scratch"] if seed % 2 else ["scratch", "reader"]
        info = {"seed": seed, "order": order, "maps": layout, "files": {}}
        files = info["files"]
        arrays = {}
        jax.block_until_ready((p, reader, batches, st))
        t = now()
        curve = [np.asarray(probe(reader[0], obs, noise)) == target]
        times = []
        for k, r in batches:
            start = now()
            reader, _ = jax.block_until_ready(learn(reader, k, r))
            times.append(now() - start)
            curve.append(np.asarray(probe(reader[0], obs, noise)) == target)
        info["pre_s"] = now() - t
        info["pre_actions"] = s.UPDATES * (s.SHORT + 1) * s.BATCH
        arrays["prior"] = np.stack(curve)
        arrays["prior_seconds"] = times
        files["prior.safetensors"] = train.write_net(
            out / "prior.safetensors", reader[0]
        )
        files["prior.msgpack"] = train.save_state(out / "prior.msgpack", reader)
        for arm in order:
            init = simulate.combine(arm, p, None, reader[0])
            state = pre.startup(init, [seed], maps, False)
            jax.block_until_ready(state)
            times, curve = [], []
            t = now()
            for rate in [None, *rates]:
                if rate is not None:
                    start = now()
                    state, _ = jax.block_until_ready(
                        update(state, rate, maps, mode, frozen)
                    )
                    times.append(now() - start)
                curve.append(np.asarray(check(state.params, val, vn, mode)[0])[0, :, 0])
                if (
                    len(curve) >= 2
                    and np.mean(curve[-1]) >= d.THRESHOLD
                    and np.mean(curve[-2]) >= d.THRESHOLD
                ):
                    break
            info[arm + "_s"] = now() - t
            arrays[arm + "_seconds"] = times
            arrays[arm + "_validation"] = np.stack(curve)
            arrays[arm + "_test"] = np.asarray(score(state.params, test, tn, mode)[0])[
                0
            ]
            files[arm + ".safetensors"] = train.write_net(
                out / (arm + ".safetensors"), simulate.flat(state.params)
            )
            files[arm + ".msgpack"] = train.save_state(out / (arm + ".msgpack"), state)
        np.savez_compressed(out / "data.npz", **arrays)
        files["data.npz"] = w.digest(out / "data.npz")
        w.save_json(meta, info)
        print(
            seed,
            round(info["pre_s"], 4),
            [
                (
                    arm,
                    len(arrays[arm + "_seconds"]) * d.BLOCK,
                    round(info[arm + "_s"], 3),
                    round(float(arrays[arm + "_test"][:, 0].mean()), 3),
                )
                for arm in order
            ],
            flush=True,
        )


if __name__ == "__main__":
    run(Path("runs"))
