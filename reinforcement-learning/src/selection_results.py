"""Validate the stored notebooks and evaluation sets, then produce per-student scores."""

import csv
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("archived", "screen", "confirm", "reference", "archived_mid", "confirm_mid")
OLD = range(41, 47)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def header(path):
    with path.open("rb") as fp:
        n = int.from_bytes(fp.read(8), "little")
        fields = json.loads(fp.read(n))
    spans = sorted(v["data_offsets"] for k, v in fields.items() if k != "__metadata__")
    assert spans[0][0] == 0 and spans[-1][1] + n + 8 == path.stat().st_size
    assert all(a[1] == b[0] for a, b in itertools.pairwise(spans))
    return spans[-1][1]


def optional(rel):
    return rel.parts[0] in ("screen", "confirm") and rel.name == "actors.safetensors"


def inventory(root):
    path = root / "checkpoints.csv"
    prior = {}
    if path.exists():
        with path.open() as f:
            prior = {row["path"]: row for row in csv.DictReader(f)}
    for file in root.rglob("*.safetensors"):
        key = file.relative_to(root)
        record = {
            "path": key.as_posix(),
            "tensor_bytes": str(header(file)),
            "file_bytes": str(file.stat().st_size),
            "sha256": sha(file),
            "optional": str(int(optional(key))),
        }
        if key.as_posix() in prior:
            assert record == prior[key.as_posix()], key
        prior[key.as_posix()] = record
    for key, item in prior.items():
        if not (root / key).is_file():
            assert optional(Path(key)) and item["optional"] == "1", key
    write_csv(path, [prior[key] for key in sorted(prior)])
    return prior


def books(folder, info, source):
    meta = read(folder / f"{source}.json")
    assert (
        meta["sha"]
        == sha(folder / f"{source}.safetensors")
        == info["notes_sha"][source]
    )
    width = max(meta["budgets"])
    assert header(folder / f"{source}.safetensors") == len(meta["entries"]) * width * 24
    assert sum(meta["pool_action_counts"]) == 4096
    for entry in meta["entries"]:
        ids = entry["positions"]
        assert len(set(ids)) == len(ids) == width and min(ids) >= 0 and max(ids) < 4096
    return meta


def measured(split, row):
    if split == "screen":
        return row["steps"] in (0, 512)
    if split == "confirm" and row["source"] == "real":
        return row["steps"] == 512
    return True


def read_seed(root, split, seed, catalog):
    folder = root / split / str(seed)
    info = read(folder / "index.json")
    rows = info["rows"]
    folder_name = folder.relative_to(root).as_posix()
    path = f"{folder_name}/actors.safetensors"
    assert catalog[path]["sha256"] == info["actors_sha"]
    assert int(catalog[path]["tensor_bytes"]) == 20500 * len(rows)
    if split.endswith("_mid"):
        split = split.removesuffix("_mid")
        parent = read(root / f"{split}/{seed}/index.json")
        assert info["verified_steps"] == [64, 512]
        assert info["parent_sha"] == parent["actors_sha"]
        assert info["notes_sha"] == parent["notes_sha"]
        assert {(r["history"], r["steps"]) for r in rows} == {
            (h, k) for h in ("former", "fresh", "reset", "flight") for k in (128, 256)
        }
    elif split == "archived":
        assert isinstance(info["replicated"], bool)
        assert info["flight_sha"] == sha(root / "archived/flight-only.safetensors")
        assert info["notes_sha"] == sha(
            ROOT / f"lander/return/notes-{seed}/notes.safetensors"
        )
    elif split in ("screen", "confirm"):
        for source in ("real", "synthetic"):
            book = books(folder, info, source)
            if split == "confirm":
                assert (
                    book["teacher_sha"]
                    == read(root / f"prep/{seed}/transfer.json")["source_sha"]
                )
            else:
                assert book["teacher_sha"] == sha(
                    ROOT / f"lander/return/external-{seed}/actor-0.safetensors"
                )
    actual_split = "confirm" if split == "reference" else split
    assert read(folder / "flight.json")["routes_sha"] == sha(
        root / actual_split / "routes.safetensors"
    )
    origin = {"archived": 9120000, "screen": 9130000, "confirm": 9140000}[actual_split]
    with np.load(folder / "scores.npz") as raw:
        assert str(raw["sha"]) == info["actors_sha"]
        l, f, t = raw["land"], raw["flight"], raw["times"]
        assert list(raw["starts"]) == list(range(origin, origin + 100)) + list(
            range(origin + 501, origin + 533)
        )
    assert l.shape == (len(rows), 132, 3) and f.shape == (len(rows), 512)
    assert f.min() >= 0 and f.max() <= 12
    for index, row in enumerate(rows):
        assert row["index"] == index and row["seed"] == seed
        if not measured(split, row):
            continue
        assert np.isfinite(l[index]).all() and t[index] > 0, (folder, index)
        check = l[index, 100:, 0].reshape(2, 16).mean(1)
        test = l[index, :100]
        assert np.isin(test[:, 2], [0, 1]).all()
        source = row["source"]
        n = row.get("k", 256 if source in ("exact", "shuffled") else 0)
        yield {
            "split": split,
            "seed": seed,
            "history": row["history"],
            "source": source,
            "method": row.get("method", ""),
            "draw": row.get("draw", 0),
            "notes": n,
            "steps": row["steps"],
            "notes_bytes": n * 24,
            "deployed_bytes": 20396 if source == "separate" else 20500,
            "landing_count": int(test[:, 2].sum()),
            "course_count": int((f[index] == 12).sum()),
            "landing": test[:, 2].mean(),
            "flight": (f[index] == 12).mean(),
            "return": round(test[:, 0].mean(), 7),
            "pass": int(min(check) >= 200),
            "both90": int(test[:, 2].sum() >= 90 and (f[index] == 12).mean() >= 0.9),
            "training_s": row["seconds"],
            "timed_together": info.get("batch_size", 1),
            "eval_actions": int(l[index, :, 1].sum()),
            "eval_s": t[index],
            "file": path,
            "index": index,
        }


def validate(root):
    catalog = inventory(root)
    protocol = read(root / "confirm/protocol.json")
    if (root / "protocol.json").is_file():
        assert protocol == read(root / "protocol.json")
    seeds = protocol["seeds"]
    assert len(set(seeds)) == len(seeds) and not set(seeds).intersection(OLD)
    assert read(root / "prep/lessons.json")["seeds"] == seeds
    archived = read(root / "archived/flight-only.json")
    assert archived["teacher_sha"] == sha(root / "archived/teachers.safetensors")
    assert archived["sha"] == sha(root / "archived/flight-only.safetensors")
    raw = read(root / "prep/independent/run.json")
    assert raw["seeds"] == seeds and raw["arms"] == ["scratch"]
    trans = read(root / "prep/transfer.json")
    assert trans["seeds"] == seeds and trans["teacher_sha"] == sha(
        root / "prep/independent/final.safetensors"
    )
    assert trans["tiny_sha"] == sha(root / "prep/tiny.safetensors")
    for seed in seeds:
        folder = root / "prep" / str(seed)
        ppo = read(folder / "ppo.json")
        state = read(folder / "transfer.json")
        assert sha(folder / "start.safetensors") == state["sha"]
        assert sha(folder / "teacher.safetensors") == state["teacher_sha"]
        assert ppo["curve"][-1]["sha"] == state["source_sha"]
        for entry in ppo["curve"]:
            assert entry["sha"] == sha(
                folder / f"lander-{entry['actions']}.safetensors"
            )
        assert ppo["actions"] == protocol["landing_actions"]
    scores = []
    for split, count in zip(SPLITS, (28, 85, 37, 3, 8, 8), strict=True):
        for seed in OLD if split.removesuffix("_mid") in SPLITS[:2] else seeds:
            records = list(read_seed(root, split, seed, catalog))
            assert len(records) == count, (seed, split, len(records))
            scores.extend(records)
    write_csv(root / "scores.csv", scores)
    return scores


def series(
    scores,
    split,
    source,
    history="former",
    steps=512,
    method="",
    notes=None,
    metric="landing",
):
    groups = defaultdict(list)
    for r in scores:
        if (r["split"], r["source"], r["history"], r["steps"], r["method"]) != (
            split,
            source,
            history,
            steps,
            method,
        ):
            continue
        if notes is None or notes == r["notes"]:
            groups[r["seed"]].append(r[metric])
    assert groups, (split, source, history, steps, method, notes)
    draws = (
        5
        if method in ("uniform", "balanced") and (split == "screen" or source == "real")
        else 1
    )
    assert all(len(g) == draws for g in groups.values()), (
        split,
        source,
        history,
        method,
        notes,
    )
    return {k: mean(v) for k, v in sorted(groups.items())}


def paired(a, b):
    assert set(a) == set(b) and len(a) > 1
    d = np.array([a[k] - b[k] for k in sorted(a)]) * 100
    idx = np.random.default_rng(735019).integers(0, len(d), size=(10000, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return {
        "mean": d.mean(),
        "low": lo,
        "high": hi,
        "sd": d.std(ddof=1),
        "n": len(d),
        "wins": int((d > 1e-9).sum()),
        "losses": int((d < -1e-9).sum()),
    }
