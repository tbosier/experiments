"""Regenerate measurements using archived arrays. No GPU or JAX needed."""

import hashlib
import json
from pathlib import Path

import numpy as np
import settings as s

ROOT = Path(__file__).resolve().parent
LABELS = {
    "gru": "GRU",
    "slow": "GRU, longer initial retention",
    "transformer": "Full Transformer",
    "notes": "Four-note Transformer",
}
WRITERS = ("trained", "initial", "last", "marked")
EXTRA = ("deduplicate", "reward", "shuffled", "rare")
STAGES = ("short", "direct", "transfer")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def take(rows, **conditions):
    return [r for r in rows if all(r[k] == v for k, v in conditions.items())]


def mean(rows, key):
    return float(np.mean([r[key] for r in rows]))


def quartets(data):
    with np.load(data / "test" / "trials.npz") as z:
        trials = dict(z)
    t = trials["customer"].astype(int)
    y = trials["answer"].astype(int)
    notes = np.fromfile(data / "test" / "notes.bin", np.uint8).reshape(-1, 4)
    slots = np.arange(s.TEST) % 4
    np.testing.assert_array_equal(notes[np.arange(s.TEST), slots], t * 4 + y)
    np.testing.assert_array_equal(np.bincount(y), np.full(4, 1024))
    order = np.arange(s.TEST) - 16 * y * 4**t
    ids = np.column_stack(
        [np.flatnonzero(y == 0) + 16 * k * 4 ** t[y == 0] for k in range(4)]
    )
    assert ids.shape == (1024, 4)
    assert (order[ids] == ids[:, :1]).all()
    assert (y[ids] == np.arange(4)).all()
    masked = notes.copy()
    masked[np.arange(s.TEST), slots] = 255
    for x in [masked, t, trials["road"], trials["noise"]]:
        assert (x[ids] == x[ids[:, :1]]).all()
    return ids, notes, t, y


def training(root):
    scores = []
    curves = []
    ids, notes, _, y = quartets(root)
    distinct = (np.diff(np.sort(notes % 4, axis=1), axis=1) != 0).all(axis=1)
    assert distinct.sum() == 384
    for arm in s.ARMS:
        for first in s.SEEDS[:: s.GROUP]:
            base = root / "main" / arm / str(first)
            pre = read(base / "short" / "record.json")
            for stage in STAGES:
                src = base / stage
                m = read(src / "record.json")
                assert (m["arch"], m["stage"]) == (arm, stage)
                assert m["seeds"] == list(range(first, first + s.GROUP))
                assert m["gap"] == (s.SHORT if stage == "short" else s.LONG)
                assert m["stream"] == (1 if stage == "short" else 2)
                assert m["steps_per_update"] == (m["gap"] + 1) * s.BATCH
                assert m["updates"] == s.UPDATES and m["interval"] == s.BLOCK
                expected = (
                    pre["files"]["end.safetensors"] if stage == "transfer" else None
                )
                assert m["parent"] == expected
                for name, sha in m["files"].items():
                    if (src / name).exists() or name == "scores.npz":
                        assert digest(src / name) == sha
                with np.load(src / "scores.npz") as z:
                    data = dict(z)
                with np.load(
                    root / "audit" / arm / str(first) / stage / "audit.npz"
                ) as z:
                    audit = dict(z)
                seconds = np.r_[0.0, data["seconds"].cumsum()]
                assert np.allclose(seconds[-1], m["train_s"])
                assert np.isfinite(data["train"]).all() and data["train"].shape == (
                    s.UPDATES,
                    s.GROUP,
                    3,
                )
                assert data["val"].shape == (s.UPDATES // s.BLOCK + 1, s.GROUP, s.VALID)
                for key in [
                    "gap8",
                    "gap50",
                    "gap100",
                    "gap200",
                    "restore",
                    "edit",
                    "decoy",
                    "fifo",
                    "selected",
                ]:
                    assert audit[key].shape == (s.GROUP, s.TEST)
                    assert audit[key].max() < 4
                for i, seed in enumerate(m["seeds"]):
                    val = data["val"][:, i].mean(1)
                    hit = val >= s.THRESHOLD
                    pairs = np.flatnonzero(hit[:-1] & hit[1:]) + 1
                    idx = int(pairs[0]) if len(pairs) else len(val) - 1
                    assert data["selected"][i] == idx
                    key = {"arm": arm, "stage": stage, "seed": seed}
                    for j, v in enumerate(val):
                        curves.append(
                            dict(
                                **key,
                                updates=j * s.BLOCK,
                                actions=m["steps_per_update"] * j * s.BLOCK,
                                seconds=float(seconds[j]),
                                accuracy=float(v),
                            )
                        )
                    pred = audit["gap100"][i]
                    ok = pred == y
                    if idx == len(val) - 1:
                        np.testing.assert_array_equal(
                            audit["selected"][i], audit[f"gap{m['gap']}"][i]
                        )
                    assert (audit["fifo"][i] == y).mean() == 0.25
                    if arm == "notes":
                        np.testing.assert_array_equal(pred, audit["restore"][i])
                    record = dict(
                        **key,
                        passed=int(bool(len(pairs))),
                        charged=idx * s.BLOCK,
                        actions=m["steps_per_update"] * idx * s.BLOCK,
                        seconds=float(seconds[idx]),
                        pre_actions=(s.SHORT + 1) * s.BATCH * s.UPDATES
                        if stage == "transfer"
                        else 0,
                        pre_seconds=pre["train_s"] if stage == "transfer" else 0.0,
                        final_seconds=m["train_s"],
                        final_actions=m["steps_per_update"] * s.UPDATES,
                        curve=float(np.trapezoid(val) / (len(val) - 1)),
                        initial=float(val[0]),
                        validation=float(val[-1]),
                        selected=float((audit["selected"][i] == y).mean()),
                        road=float(audit["road_hits"][i].mean() / m["gap"]),
                        distinct=float(ok[distinct].mean()),
                        all_four=float(ok[ids].all(1).mean()),
                        target_change=float((audit["edit"][i] != pred).mean()),
                        edit_correct=float((audit["edit"][i] == (y + 1) % 4).mean()),
                        decoy_change=float((audit["decoy"][i] != pred).mean()),
                    )
                    for field in (
                        "gap8",
                        "gap50",
                        "gap100",
                        "gap200",
                        "restore",
                        "fifo",
                    ):
                        record[field] = float((audit[field][i] == y).mean())
                    scores.append(record)
    return scores, curves


def writing(root):
    yield from writes_for(root, "retention", WRITERS)
    yield from writes_for(root, "writer", EXTRA)


def writes_for(root, folder, methods):
    src = root / folder
    for name, sha in read(src / "files.json").items():
        assert digest(src / name) == sha
    answer = np.load(src / "answers.npy")
    ids, _, query, y = quartets(root)
    for start in range(0, len(s.SEEDS), s.GROUP):
        first = s.SEEDS[start]
        mem = np.fromfile(src / f"memory-{first}.bin", np.uint8).reshape(
            s.GROUP, len(methods), s.TEST, 4
        )
        if methods == EXTRA:
            with np.load(src / f"fit-{first}.npz") as d:
                tables = d["rank"]
                assert d["history"].shape == (s.GROUP, 128, 2, 2)
                assert np.isfinite(d["logits"]).all()
                assert (d["counts"].sum(1) == 128 * 256 * 104).all()
                assert (
                    np.argsort(np.argsort(d["logits"], -1), -1) == tables[:, :2]
                ).all()
            assert (np.diff(np.sort(mem[:, 0], axis=-1), axis=-1) != 0).all()
        else:
            tables = np.fromfile(src / f"tables-{first}.bin", np.uint8).reshape(
                s.GROUP, 2, 20
            )
            assert (mem[:, 3] < 16).all()
        assert (np.sort(tables, axis=-1) == np.arange(20)).all()
        assert mem.max() < 20
        for i in range(s.GROUP):
            for j, writer in enumerate(methods):
                kept = mem[i, j]
                ok = answer[start + i, j] == y
                yield {
                    "seed": first + i,
                    "writer": writer,
                    "success": float(ok.mean()),
                    "all_four": float(ok[ids].all(1).mean()),
                    "unique": float(
                        1
                        + np.count_nonzero(
                            np.diff(np.sort(kept, axis=-1), axis=-1), axis=1
                        ).mean()
                    ),
                    "count": float((kept < 16).sum(1).mean()),
                    "requested": float(((kept // 4) == query[:, None]).any(1).mean()),
                    "complete": float((kept < 16).all(1).mean()),
                }


def differences(scores, writes):
    rng = np.random.default_rng(46172)
    indices = rng.integers(0, len(s.SEEDS), (20000, len(s.SEEDS)))

    def diff(a, b, field, x, y):
        assert [r["seed"] for r in x] == [r["seed"] for r in y] == list(s.SEEDS)
        v = np.array([i[field] - j[field] for i, j in zip(x, y, strict=True)])
        lo, hi = np.quantile(v[indices].mean(1), [0.025, 0.975])
        return {
            "first": a,
            "second": b,
            "field": field,
            "delta": float(v.mean()),
            "lo": float(lo),
            "hi": float(hi),
            "positive": int((v > 0).sum()),
        }

    for a, b in [
        ("transformer", "gru"),
        ("transformer", "slow"),
        ("notes", "transformer"),
    ]:
        x, y = [take(scores, arm=m, stage="direct") for m in (a, b)]
        for field in ("gap100", "curve", "actions", "seconds", "all_four"):
            yield diff(a, b, field, x, y)
    for a in s.ARMS:
        yield diff(
            a + " after short",
            a + " direct",
            "gap100",
            take(scores, arm=a, stage="transfer"),
            take(scores, arm=a, stage="direct"),
        )
    for baseline in WRITERS[1:]:
        yield diff(
            "trained",
            baseline,
            "success",
            take(writes, writer="trained"),
            take(writes, writer=baseline),
        )
    for a, b in [
        ("deduplicate", "trained"),
        ("reward", "trained"),
        ("reward", "shuffled"),
        ("reward", "rare"),
    ]:
        yield diff(a, b, "success", take(writes, writer=a), take(writes, writer=b))
