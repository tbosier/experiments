"""Paired continuous inventory control, synchronized on a single CUDA device."""

from pathlib import Path
from time import perf_counter as now

import design as d
import jax
import measure as a
import numpy as np
from flax import serialization
from jax import random as r
from safetensors.numpy import save_file

import learner as l

wait = jax.block_until_ready


def stream(seed, count, source):
    key = r.fold_in(r.PRNGKey(seed), source)
    return list(r.split(key, count).reshape(-1, d.BLOCK, 2))


def dump(folder, name, state):
    path = folder / (name + ".msgpack")
    path.write_bytes(serialization.to_bytes(jax.device_get(state)))
    return a.sha(path)


class Trial:
    def __init__(self, root):
        self.root = root
        summary = a.read(root / "rules.json")
        assert summary["sha"] == a.sha(root / "rules.npz")
        self.rules = summary["sha"]
        with np.load(root / "rules.npz") as z:
            assert a.choose(z["grid"], z["panels"]) == summary["chosen"]
            self.limit = a.pooled(z["panels"][summary["chosen"]["standard"]])["cost"]
        self.val = l.cases(r.PRNGKey(d.V_KEY), d.TARGET, d.VALID)
        self.test = l.cases(r.PRNGKey(d.T_KEY), d.TARGET, d.TEST)
        self.ret = {
            s: l.cases(r.PRNGKey(d.RET_KEY + s), s, d.VALID)
            for s in (d.SMALL, d.SINGLE)
        }
        wait((self.val, self.test, self.ret))
        self.setup()

    def setup(self):
        p = l.init(99)
        state = (p, l.OPT.init(p))
        k = stream(99, d.BLOCK, 11)[0]
        wait((state, k))
        clocks = {}
        for size in [d.TARGET, d.SMALL, d.SINGLE]:
            t = now()
            wait(l.train(state, k, size))
            clocks["first_train_" + str(size)] = now() - t
        for name, b in [("val", self.val), ("test", self.test), *self.ret.items()]:
            t = now()
            wait(l.evaluate(p, b))
            clocks["first_eval_" + str(name)] = now() - t
        data = {
            "params": sum(x.size for x in p.values()),
            "first_calls_s": clocks,
            "device": jax.devices()[0].device_kind,
            "jax": jax.__version__,
        }
        if not (self.root / "setup.json").exists():
            a.write_json(self.root / "setup.json", data)
        print("setup", data, "limit", float(self.limit), flush=True)

    def run(self, seed, arm):
        folder = self.root / str(seed) / arm
        folder.mkdir(parents=True, exist_ok=True)
        record = folder / "record.json"
        if record.exists():
            info = a.read(record)
            assert (info["seed"], info["arm"], info["rules"]) == (seed, arm, self.rules)
            for k, v in info["files"].items():
                assert a.sha(folder / k) == v
            return
        p = l.init(seed)
        size = d.ARM[arm]
        arrays = {}
        files = {}
        prior = 0.0
        if size:
            state = (p, l.OPT.init(p))
            src = stream(seed, d.PRIOR, 21)
            wait((state, src))
            logs = []
            t = now()
            for k in src:
                state, log = wait(l.train(state, k, size))
                logs.append(log)
            prior = now() - t
            arrays["lesson"] = np.concatenate(logs)
            files["lesson.msgpack"] = dump(folder, "lesson", state)
            p = state[0]
        state = (p, l.OPT.init(p))
        keys = stream(seed, d.CAP, 22)
        wait((state, keys))
        params, logs, panels, times, elapsed = [], [], [], [], []
        begin = now()
        for k in [None, *keys]:
            if k is not None:
                t = now()
                state, log = wait(l.train(state, k, d.TARGET))
                times.append(now() - t)
                logs.append(log)
            params.append(state[0])
            val = np.asarray(l.evaluate(state[0], self.val))
            panels.append(val.reshape(2, -1, len(d.METRICS)).sum(1, dtype=np.float64))
            elapsed.append(now() - begin)
        panels = np.stack(panels)
        arrays.update(
            validation=panels,
            seconds=times,
            elapsed=elapsed,
            training=np.concatenate(logs),
        )
        stop = a.stopping(panels, self.limit)
        idx = {
            "zero": 0,
            "stop": stop["stop"],
            "best": stop["best"],
            "equal": (d.CAP - (d.PRIOR if size else 0)) // d.BLOCK,
            "end": len(params) - 1,
        }
        for i in sorted(set(idx.values())):
            arrays["test_" + str(i)] = np.asarray(l.evaluate(params[i], self.test))
        for n, b in self.ret.items():
            for tag in ("zero", "end"):
                arrays[f"old_{n}_{tag}"] = np.asarray(l.evaluate(params[idx[tag]], b))
        assert all(np.isfinite(x).all() for x in arrays.values())
        np.savez_compressed(folder / "raw.npz", **arrays)
        files["raw.npz"] = a.sha(folder / "raw.npz")
        save_file(
            {k: np.stack([np.asarray(p[k]) for p in params]) for k in params[0]},
            folder / "path.safetensors",
        )
        files["path.safetensors"] = a.sha(folder / "path.safetensors")
        files["end.msgpack"] = dump(folder, "end", state)
        a.write_json(
            record,
            {
                "seed": seed,
                "arm": arm,
                "lesson_s": prior,
                "rules": self.rules,
                "selected": idx,
                "stopping": stop,
                "files": files,
            },
        )
        print(
            seed,
            arm,
            "pass",
            stop["hit"],
            "updates",
            idx["stop"] * d.BLOCK,
            "s",
            round(elapsed[idx["stop"]] + prior, 4),
            "before/stop/end",
            [
                [round(float(stats[f]), 4) for f in ("fill", "on_time", "cost")]
                for stats in [
                    a.pooled(arrays["test_" + str(idx[t])])
                    for t in ("zero", "stop", "end")
                ]
            ],
            flush=True,
        )


if __name__ == "__main__":
    trial = Trial(Path("runs/main"))
    arms = list(d.ARM)
    for i, seed in enumerate(d.SEEDS):
        for j in range(len(arms)):
            trial.run(seed, arms[(i + j) % len(arms)])
