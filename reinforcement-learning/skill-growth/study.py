"""Run the curriculum, branched transfer and continuous play on one GPU."""

import argparse
import time
from pathlib import Path
from time import perf_counter as clock

import design as d
import jax
import jax.numpy as j
import numpy as np
import pilot as p
import train
import workshop as env
import world as w
from courses import N_LESSONS, TARGETS
from safetensors.numpy import load_file
from world import R

ROOT = Path("runs")


@jax.jit
def score(params, boards, keys):
    def one(net, board, key):
        n = len(board.age)
        noise = R.gumbel(R.PRNGKey(key), (env.LIMIT, n, 6))

        def advance(i, state):
            c, alive, steps = state
            h, logits, _ = p.act(net, c.h, env.observe(c.board), c.prev, c.reward)
            act = j.argmax(logits + noise[i], -1).astype(j.int32)
            new, r, done, _ = env.step(c.board, act)
            return (
                p.Carry(new, h, act, r),
                alive & ~done,
                j.where(alive & (r > 0), i + 1, steps),
            )

        zero = p.blank(board), j.ones(n, bool), j.zeros(n, j.int32)
        return jax.lax.fori_loop(0, env.LIMIT, advance, zero)[2].astype(j.uint8)

    return jax.vmap(one)(params, boards, keys)


@jax.jit
def update(states, bank, rates):
    return p.train_block(states, bank, rates, env)


@jax.jit
def initial(seeds):
    return jax.vmap(lambda s: p.init(R.PRNGKey(s)))(seeds)


@jax.jit
def start(params, seeds, streams, bank, tasks):
    def one(net, seed, stream, ids):
        return p.start(net, R.fold_in(R.PRNGKey(seed), stream), bank, ids, env)

    return jax.vmap(one)(params, seeds, streams, tasks)


def rates(limit):
    values = p.LR * (1 - 0.88 * np.arange(limit) / limit)
    return [
        j.asarray(np.repeat(a[:, None], d.GROUP, axis=1), dtype=j.float32)
        for a in np.split(values, limit // d.BLOCK)
    ]


def duplicate(board):
    return jax.tree.map(lambda a: j.broadcast_to(a, (d.GROUP, *a.shape)), board)


def evaluate(params, boards, keys):
    return np.asarray(score(params, boards, j.array(keys, j.int32)))


class Run:
    def __init__(self, out):
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        assert p.ACTIONS == d.ACTIONS
        env.maps(ROOT)
        self.bank, old, self.val, self.test = env.banks(ROOT)
        self.old = duplicate(old)
        self.old_keys = [80651] * d.GROUP
        self.lr = {n: rates(n) for n in (d.LESSON_UPDATES, d.GAME_UPDATES)}
        self.sha = w.digest(ROOT / "maps.npz")
        self.setup()

    def setup(self):
        ids = j.arange(d.GROUP, dtype=j.int32)
        s = start(
            initial(ids), ids, ids, self.bank, j.zeros((d.GROUP, p.LANES), j.int32)
        )
        checks = [w.subset(self.val, ids), w.subset(self.test, ids), self.old]
        lr = self.lr[d.GAME_UPDATES][0]
        jax.block_until_ready((s, checks, lr))
        t = clock()
        update.lower(s, self.bank, lr).compile()
        for b in checks:
            score.lower(s.params, b, ids).compile()
        comp = clock() - t
        t = clock()
        warm_state, _ = jax.block_until_ready(update(s, self.bank, lr))
        jax.block_until_ready(update(warm_state, self.bank, lr))
        warm = clock() - t
        t = clock()
        for b in checks:
            jax.block_until_ready(score(s.params, b, ids))
        info = {
            "jax": jax.__version__,
            "device": jax.devices()[0].device_kind,
            "params": sum(t.size for t in s.params.values()) // d.GROUP,
            "maps": self.sha,
            "compile_s": comp,
            "warm_train_s": warm,
            "warm_eval_s": clock() - t,
            "warm_steps": 2 * p.ACTIONS * d.GROUP * d.BLOCK,
            "group": d.GROUP,
            "block": d.BLOCK,
        }
        w.save_json(self.out / f"setup-{time.time_ns()}.json", info)
        print("setup", info, flush=True)

    def phase(
        self,
        name,
        seeds,
        params,
        parent,
        stage=0,
        repeat=False,
        targets=None,
        history=None,
    ):
        dest = self.out / name
        dest.mkdir(parents=True, exist_ok=True)
        lesson = targets is None
        if lesson:
            tasks = [d.schedule(s, stage, repeat) for s in seeds]
            streams = [100 + stage] * len(seeds)
            budget = d.LESSON_UPDATES
        else:
            ids = j.array(targets) - N_LESSONS
            tasks = [[t] * p.LANES for t in targets]
            streams = [200 + t for t in targets]
            val = w.subset(self.val, ids)
            test = w.subset(self.test, ids)
            budget = d.GAME_UPDATES
        meta = {
            "name": name,
            "seeds": list(seeds),
            "parent": parent,
            "stage": stage,
            "targets": targets,
            "history": history,
            "repeat": repeat,
            "streams": streams,
            "maps": self.sha,
            "budget": budget,
            "block": d.BLOCK,
        }
        record = dest / "record.json"
        if record.exists():
            saved = w.read(record)
            assert all(saved[k] == v for k, v in meta.items()), name
            for file, sha in saved["hashes"].items():
                assert w.digest(dest / file) == sha
            return jax.device_put(load_file(dest / "policy.safetensors")), saved[
                "hashes"
            ]["policy.safetensors"]
        t = clock()
        state = start(
            params,
            j.array(seeds, j.int32),
            j.array(streams, j.int32),
            self.bank,
            j.array(tasks, j.int32),
        )
        jax.block_until_ready(state)
        pre = clock() - t
        curve = []
        snapshots = [params]
        metrics = []
        seconds = []
        extra = {}
        t = clock()
        if not lesson:
            extra["zero"] = evaluate(params, test, [60200 + x for x in targets])
            curve.append(evaluate(params, val, [50100 + x for x in targets]))
        for lr in self.lr[budget]:
            jax.block_until_ready((state, lr))
            begin = clock()
            state, m = update(state, self.bank, lr)
            jax.block_until_ready((state, m))
            seconds.append(clock() - begin)
            metrics.append(np.asarray(m))
            if not lesson:
                snapshots.append(state.params)
                curve.append(evaluate(state.params, val, [50100 + x for x in targets]))
        assert np.array_equal(np.asarray(state.carry.board.task), tasks)
        assert np.isfinite(metrics).all()
        if lesson or history is not None:
            extra["old"] = evaluate(state.params, self.old, self.old_keys)
        if not lesson:
            extra["val"] = np.array(curve)
            passed = (extra["val"] > 0).mean(-1) >= d.THRESHOLD
            hit = passed[:-1] & passed[1:]
            chosen = np.where(hit.any(0), 1 + hit.argmax(0), len(snapshots) - 1)
            best = jax.tree.map(
                lambda *values: j.stack([v[i] for i, v in enumerate(values)]),
                *(snapshots[a] for a in chosen),
            )
            extra["selected"] = evaluate(best, test, [60200 + x for x in targets])
            extra["index"] = chosen
            extra["test"] = evaluate(state.params, test, [60200 + x for x in targets])
        if history is not None:
            # Retest every earlier game with the original noise and original test layouts.
            earlier = []
            for row in history:
                earlier.append(
                    evaluate(
                        state.params,
                        w.subset(self.test, j.array(row) - N_LESSONS),
                        [60200 + x for x in row],
                    )
                )
            extra["previous"] = np.array(earlier, dtype=np.uint8).reshape(
                len(history), d.GROUP, env.NTEST
            )
        run_s = clock() - t
        t = clock()
        np.savez(
            dest / "data.npz",
            lanes=tasks,
            train=np.concatenate(metrics),
            seconds=seconds,
            **extra,
        )
        hashes = {
            "data.npz": w.digest(dest / "data.npz"),
            "policy.safetensors": train.write_net(
                dest / "policy.safetensors", state.params
            ),
            "resume.msgpack": train.save_state(dest / "resume.msgpack", state),
        }
        if not lesson:
            hashes["selected.safetensors"] = train.write_net(
                dest / "selected.safetensors", best
            )
        w.save_json(
            record,
            dict(
                **meta,
                init_s=pre,
                train_s=sum(seconds),
                run_s=run_s,
                save_s=clock() - t,
                hashes=hashes,
            ),
        )
        if lesson:
            wins = (extra["old"] > 0).reshape(d.GROUP, N_LESSONS, -1).mean(-1)
            result = [
                (round(float(x.mean()) * 100, 1), int(sum(x >= d.THRESHOLD)))
                for x in wins
            ]
        else:
            result = (np.array(curve) > 0).mean((1, 2)).round(2).tolist()
        print(name, round(sum(seconds), 2), result, flush=True)
        return state.params, hashes["policy.safetensors"]

    def group(self, seeds, pilot):
        root = f"{seeds[0]}/"
        base = initial(j.array(seeds, j.int32)), None
        sources = {"scratch": base}
        for repeat in [False, True]:
            if repeat and pilot:
                break
            current = sources["six"] if repeat else base
            for k in range(2 if repeat else 1, 5):
                name = d.prep(k, repeat)
                current = self.phase(
                    root + name, seeds, *current, stage=k, repeat=repeat
                )
                sources["repeat" if repeat else name] = current
        if pilot:
            return
        for i in range(len(TARGETS)):
            for n in range(len(d.CONDITIONS)):
                a = d.CONDITIONS[(i + n + seeds[0]) % len(d.CONDITIONS)]
                self.phase(
                    root + f"games/{TARGETS[i]}-{a}",
                    seeds,
                    *sources[a],
                    targets=[TARGETS[i]] * len(seeds),
                )
        for mode in d.SEQUENCES:
            history = []
            current = sources["full"]
            for pos, targets in enumerate(
                zip(*(d.games(s, mode) for s in seeds), strict=True)
            ):
                row = list(targets)
                current = self.phase(
                    root + f"{mode}/{pos + 1}",
                    seeds,
                    *current,
                    targets=row,
                    history=history,
                )
                history.append(row)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--pilot", action="store_true")
    args = cli.parse_args()
    study = Run(ROOT / ("pilot" if args.pilot else "main"))
    seeds = (903, 904, 905) if args.pilot else d.SEEDS
    for first in range(0, len(seeds), d.GROUP):
        study.group(seeds[first : first + d.GROUP], args.pilot)
