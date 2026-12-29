"""Paired PPO simulations, checkpointing and synchronized training clocks."""

import time
from pathlib import Path
from time import perf_counter as now

import agent as a
import depot as e
import jax
import jax.numpy as j
import numpy as np
import practice as pre
import protocol as d
import train
import world as w
from safetensors.numpy import load_file


def unpack(path):
    p = load_file(path)
    reader = {
        k.removeprefix("reader."): v for k, v in p.items() if k.startswith("reader.")
    }
    return jax.device_put(
        {
            **{k: v for k, v in p.items() if not k.startswith("reader.")},
            "reader": reader,
        }
    )


def flat(p):
    return {
        **{k: v for k, v in p.items() if k != "reader"},
        **{"reader." + k: v for k, v in p["reader"].items()},
    }


def combine(arm, base, nav, reader):
    p = nav if arm in ("nav", "both") else base
    return {**p, "reader": reader} if arm in ("reader", "both", "frozen") else p


class Study:
    def __init__(self, folder):
        self.root = folder / "main"
        self.root.mkdir(exist_ok=True, parents=True)
        self.bank, self.val, self.test = e.maps(folder)
        self.maps = w.digest(folder / "layouts.npz")
        self.vn = pre.noise(d.VALID, d.VAL_NOISE)
        self.tn = pre.noise(d.TEST, d.TEST_NOISE)
        self.rates = {k: pre.rates(k) for k in set(d.BUDGET)}
        self.setup()

    def setup(self):
        p = pre.fresh(d.PILOT)
        state = pre.startup(p, d.PILOT, self.bank, False)
        lr = self.rates[d.LIMIT][0]
        mode = j.int32(d.FREIGHT)
        frozen = j.array(False)
        jax.block_until_ready(
            (state, self.bank, self.test, self.val, self.vn, self.tn, self.rates)
        )
        t = now()
        self.run = a.block.lower(state, lr, self.bank, mode, frozen).compile()
        self.check = a.evaluate.lower(p, self.val, self.vn, mode).compile()
        self.score = a.evaluate.lower(p, self.test, self.tn, mode).compile()
        comp = now() - t
        t = now()
        for _ in range(2):
            state, _ = jax.block_until_ready(
                self.run(state, lr, self.bank, mode, frozen)
            )
        warm = now() - t
        jax.block_until_ready(self.check(p, self.val, self.vn, mode))
        jax.block_until_ready(self.score(p, self.test, self.tn, mode))
        info = {
            "device": jax.devices()[0].device_kind,
            "jax": jax.__version__,
            "maps": self.maps,
            "compile_s": comp,
            "warm_s": warm,
            "warm_actions": d.GROUP * d.ACTIONS * 2 * d.BLOCK,
            "params": sum(x.size for x in flat(p).values()) // d.GROUP,
        }
        w.save_json(self.root / f"setup-{time.time_ns()}.json", info)
        print("setup", info, flush=True)

    def phase(self, seeds, variant, arm, params, parents):
        path = self.root / str(seeds[0]) / d.NAMES[variant] / arm
        path.mkdir(exist_ok=True, parents=True)
        file = path / "record.json"
        info = {
            "variant": variant,
            "arm": arm,
            "seeds": list(seeds),
            "parents": parents,
            "limit": d.BUDGET[variant],
            "maps": self.maps,
            "block": d.BLOCK,
        }
        if file.exists():
            old = w.read(file)
            assert all(old[k] == v for k, v in info.items())
            for name, sha in old["files"].items():
                assert w.digest(path / name) == sha
            return unpack(path / "end.safetensors"), old["files"]["end.safetensors"]
        mode = j.int32(variant)
        frozen = j.array(arm == "frozen")
        state = pre.startup(params, seeds, self.bank, variant == d.LESSON)
        states = []
        times = []
        scores = []
        metrics = []
        reader = []
        jax.block_until_ready((state, mode, frozen))
        t = now()
        for lr in [None, *self.rates[info["limit"]]]:
            if lr is not None:
                jax.block_until_ready((state, lr))
                start = now()
                state, m = self.run(state, lr, self.bank, mode, frozen)
                jax.block_until_ready((state, m))
                times.append(now() - start)
                metrics.append(np.asarray(m))
            states.append(state.params)
            seg, _, prob = self.check(state.params, self.val, self.vn, mode)
            scores.append(np.asarray(seg))
            reader.append(np.asarray(prob))
        train_check = now() - t
        assert np.isfinite(metrics).all()
        if arm == "frozen" or variant == d.LESSON:
            assert train.same(state.params["reader"], params["reader"])
        scores = np.stack(scores)
        passed = scores[:, :, :, 0].mean(-1) >= d.THRESHOLD
        pair = passed[:-1] & passed[1:]
        idx = np.where(pair.any(0), 1 + pair.argmax(0), len(states) - 1)
        chosen = jax.tree.map(
            lambda *v: j.stack([q[i] for i, q in enumerate(v)]),
            *(states[i] for i in idx),
        )
        extra = {}
        for label, p in [
            ("before", params),
            ("selected", chosen),
            ("end", state.params),
        ]:
            result, actions, _ = self.score(p, self.test, self.tn, mode)
            extra[label] = np.asarray(result)
            extra[label + "_moves"] = np.asarray(actions[:, :32])
        np.savez_compressed(
            path / "data.npz",
            validation=scores,
            seconds=times,
            metrics=np.concatenate(metrics),
            readout=np.stack(reader),
            index=idx,
            **extra,
        )
        hashes = {
            "data.npz": w.digest(path / "data.npz"),
            "selected.safetensors": train.write_net(
                path / "selected.safetensors", flat(chosen)
            ),
            "end.safetensors": train.write_net(
                path / "end.safetensors", flat(state.params)
            ),
            "state.msgpack": train.save_state(path / "state.msgpack", state),
        }
        w.save_json(
            file,
            {
                **info,
                "files": hashes,
                "train_s": sum(times),
                "train_and_val_s": train_check,
            },
        )
        print(
            seeds[0],
            d.NAMES[variant],
            arm,
            round(sum(times), 3),
            "hit",
            pair.any(0).sum(),
            "updates",
            idx * d.BLOCK,
            "start,stop,end",
            np.round(
                [extra[k][:, :, 0].mean() for k in ("before", "selected", "end")], 3
            ),
            flush=True,
        )
        return state.params, hashes["end.safetensors"]

    def group(self, seeds, g):
        base = pre.fresh(seeds)
        reader, info = pre.source(seeds)
        nav, source = self.phase(seeds, d.LESSON, "single", base, {})
        for variant, arms in d.TRIALS.items():
            for i in range(len(arms)):
                arm = arms[(i + g) % len(arms)]
                parent = {}
                if arm in ("nav", "both"):
                    parent["nav"] = source
                if arm in ("reader", "both", "frozen"):
                    parent["reader"] = info["files"]["end.safetensors"]
                p = combine(arm, base, nav, reader)
                self.phase(seeds, variant, arm, p, parent)


if __name__ == "__main__":
    test = Study(Path("runs"))
    for first in range(0, len(d.SEEDS), d.GROUP):
        test.group(d.SEEDS[first : first + d.GROUP], first // d.GROUP)
