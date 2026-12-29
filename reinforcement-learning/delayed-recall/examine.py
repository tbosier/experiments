"""Test the learned policies, their reaction to altered records and saved memory after a restart."""

import argparse
from functools import partial
from pathlib import Path

import bank
import courier as c
import jax
import jax.numpy as j
import numpy as np
import settings as s
import train
import world as w
from run_study import fresh
from safetensors.numpy import load_file
from world import R

# Keep single-query and full-trajectory inference on FP32 dot products.
jax.config.update("jax_default_matmul_precision", "highest")


def alter(g, other):
    chosen = g.customer[:, None].astype(j.int32)
    mask = (g.notes // 4) == ((chosen + int(other)) % 4)
    changed = j.where(mask, (g.notes // 4) * 4 + ((g.notes % 4 + 1) % 4), g.notes)
    return g._replace(notes=changed)


def inputs(g, fifo):
    base = g._replace(road=g.road[:, : s.LONG])
    ending = 20 + g.customer[:, None]
    return {
        **{
            f"gap{gap}": c.observations(g._replace(road=g.road[:, :gap]))
            for gap in s.GAPS
        },
        "restore": j.concatenate([g.notes, ending], 1),
        "fifo": j.concatenate([fifo, ending], 1),
        "edit": c.observations(alter(base, False)),
        "decoy": c.observations(alter(base, True)),
    }


@partial(jax.jit, static_argnames=("arm",))
def decide(params, tokens, noise, arm):
    def one(p):
        x = c.embed(p, tokens)
        if arm == "gru":
            states = c.gru_all(p, x)[:, -1:]
            weights = j.zeros((tokens.shape[0], s.HEADS, 4))
        else:
            states, attention = c.transformer(p, x, arm == "notes", True)
            weights = attention[:, :, 0, :4]
        logits, _ = c.heads(p, states[:, 0])
        return (
            j.argmax(logits + noise, -1).astype(j.uint8),
            jax.nn.softmax(logits, -1),
            weights,
        )

    return jax.vmap(one)(params)


@partial(jax.jit, static_argnames=("arm",))
def drive(params, tokens, noise, arm):
    def one(p):
        logits, _ = c.forward(p, tokens, arm)
        guess = j.argmax(logits[:, :-1] + noise, -1)
        return j.sum(guess == tokens[:, 4:-1] - 16, -1).astype(j.uint8), logits[:, -1]

    return jax.vmap(one)(params)


def load(folder, verify_state):
    meta = w.read(folder / "record.json")
    for file, sha in meta["files"].items():
        if file == "state.msgpack" and not verify_state:
            continue
        if (
            file == "selected.safetensors"
            and not verify_state
            and not (folder / file).exists()
        ):
            continue
        assert w.digest(folder / file) == sha
    p = jax.device_put(load_file(folder / "end.safetensors"))
    selected = (
        jax.device_put(load_file(folder / "selected.safetensors"))
        if (folder / "selected.safetensors").exists()
        else None
    )
    if verify_state:
        template = (p, jax.vmap(c.OPT.init)(p))
        restored = train.restore(
            folder / "state.msgpack", template, meta["files"]["state.msgpack"]
        )
        assert train.same(restored[0], p)
        assert (np.asarray(restored[1][1].count) == s.UPDATES * s.EPOCHS).all()
    return p, selected


def score(folder, p, chosen, trials, noise, road_noise, g, arm, label):
    arch = "gru" if arm == "slow" else arm
    data = {}

    def evaluate(net, tokens):
        blocks = []
        for start in range(0, s.TEST, 1024):
            idx = slice(start, start + 1024)
            blocks.append(decide(net, tokens[idx], noise[idx], arch))
        return jax.tree.map(lambda *xs: j.concatenate(xs, axis=1), *blocks)

    for key, tokens in trials.items():
        pred, probs, attention = evaluate(p, tokens)
        data[key] = np.asarray(pred)
        if key == "gap100":
            data["probabilities"] = np.asarray(probs, dtype=np.float16)
            if arch != "gru":
                data["attention"] = np.asarray(attention, dtype=np.float16)
        if key == "restore":
            data["restore_probabilities"] = np.asarray(probs, dtype=np.float16)
    # Test the selected checkpoint at its own training gap. Re-evaluate full
    # causal trajectories on 256 fresh random trials to check for future leakage.
    gap = s.SHORT if label == "short" else s.LONG
    if chosen is not None:
        data["selected"] = np.asarray(evaluate(chosen, trials[f"gap{gap}"])[0])
    road = c.draw(R.PRNGKey(77900 + gap), 256, gap)
    tokens = c.observations(road)
    hits, logits = drive(p, tokens, road_noise[gap], arch)
    data["road_hits"] = np.asarray(hits)
    _, probs, _unused = decide(p, tokens, j.zeros((len(tokens), 4)), arch)
    np.testing.assert_allclose(
        np.asarray(jax.nn.softmax(logits, -1)), np.asarray(probs), rtol=1e-4, atol=5e-5
    )
    ans = np.asarray(g.answer)
    assert np.all((data["fifo"] == ans).mean(1) == 0.25)
    if arm == "notes":
        np.testing.assert_array_equal(data["restore"], data["gap100"])
    measures = [
        (data[k] == ans).mean()
        for k in ("gap8", "gap50", "gap100", "gap200", "restore", "fifo")
    ]
    print(
        folder,
        np.round(measures, 4),
        "road",
        round(data["road_hits"].mean() / gap, 4),
        flush=True,
    )
    return data


def validate(arm, seed, g):
    # Show that the actor has no access to the final customer at earlier steps.
    arch = "gru" if arm == "slow" else arm
    p = fresh(arm, (seed,) * s.GROUP)
    tokens = c.observations(g._replace(road=g.road[:, : s.LONG]))[:32]
    changed = tokens.at[:, -1].set((tokens[:, -1] + 1) % 4 + 20)

    def run(a):
        return c.forward(w.subset(p, 0), a, arch)[0]

    f = jax.jit(run)
    before, after = (np.asarray(f(z)) for z in (tokens, changed))
    np.testing.assert_array_equal(before[:, :-1], after[:, :-1])
    # The final action distribution must still be sensitive to its own input.
    assert not np.array_equal(before[:, -1], after[:, -1])


def main(root, out, verify, verify_state):
    g, noise, fifo = bank.load(root / "test")
    trials = inputs(g, fifo)
    road_noise = {
        i: R.gumbel(R.PRNGKey(78100 + i), (256, i, 4)) for i in [s.SHORT, s.LONG]
    }
    assert train.same(fresh("transformer", s.SEEDS[:4]), fresh("notes", s.SEEDS[:4]))
    count = 0
    for arm in s.ARMS:
        validate(arm, s.SEEDS[0], g)
        for first in s.SEEDS[:: s.GROUP]:
            for label in ("short", "direct", "transfer"):
                path = Path(arm) / str(first) / label
                p, selected = load(root / "main" / path, verify_state)
                data = score(
                    path, p, selected, trials, noise, road_noise, g, arm, label
                )
                target = out / path / "audit.npz"
                if verify:
                    with np.load(target) as z:
                        assert set(z.files) == set(data) | {"selected"}
                        for k, v in data.items():
                            np.testing.assert_array_equal(v, z[k])
                else:
                    assert selected is not None
                    target.parent.mkdir(exist_ok=True, parents=True)
                    np.savez_compressed(target, **data)
                count += s.GROUP * (1 + int(selected is not None))
    print("Checked", count, "saved policies on", jax.devices()[0].device_kind)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs"))
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--states", action="store_true")
    a = cli.parse_args()
    main(a.root, a.root / "audit", a.verify, a.states)
