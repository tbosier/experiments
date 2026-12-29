"""Check saved results and reconstruct every comparison without a simulator."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "causal"
SEEDS = tuple(range(41, 47))
VISITS = ("gravity", "wind", "both")
TASKS = ("home", *VISITS, "weak")
NAMES = {
    "scratch": "Scratch PPO",
    "scratch_effect": "Scratch effect PPO",
    "direct": "Home PPO",
    "direct_effect": "Home effect PPO",
    "plain_to_effect": "Home PPO → effect",
    "effect_to_plain": "Home effect → PPO",
    "series": "Sequence PPO",
    "series_effect": "Sequence effect",
    "sleep": "Sequence PPO + sleep",
    "sleep_effect": "Sequence effect + sleep",
    "mixed": "Mixed PPO",
}
SEQUENTIAL = ("series", "series_effect", "sleep", "sleep_effect")
OLD = (*SEQUENTIAL, "mixed")
SHORT = ("scratch", "scratch_effect", "direct", "direct_effect", *SEQUENTIAL)
LABELS = {
    "home": "Home",
    "gravity": "Gravity",
    "wind": "Wind",
    "both": "Both",
    "weak": "Weak thrust",
}


def take(rows, **where):
    return [r for r in rows if all(r[k] == v for k, v in where.items())]


def one(rows, **where):
    matched = take(rows, **where)
    assert len(matched) == 1, where
    return matched[0]


def mean(rows, key):
    assert len(rows)
    return float(np.mean([r[key] for r in rows]))


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def scores(array, n=32):
    x = np.asarray(array, dtype=float)
    assert x.shape == (n, 3) and np.isfinite(x).all()
    assert set(x[:, 2]).issubset({0.0, 1.0}) and np.all(
        (x[:, 1] > 0) & (x[:, 1] <= 1000)
    )
    return {
        "land": float(x[:, 2].mean()),
        "reward": float(x[:, 0].mean()),
        "duration": float(x[:, 1].mean()),
        "limit_flights": int(((x[:, 1] == 1000) & (x[:, 2] == 0)).sum()),
    }


def origins():
    with (PREVIOUS / "trials.csv").open() as f:
        old = list(csv.DictReader(f))
    data = {}
    for seed in SEEDS:
        for effect, key in [(False, "plain_plain"), (True, "effect_effect")]:
            raw = one(old, seed=str(seed), arm=key)
            path = PREVIOUS / "results" / str(seed) / raw["source"]
            rec = read(path / "result.json")
            file = path / rec["curve"][-1]["file"]
            assert sha(file) == rec["files"][file.name]
            assert int(raw["updates"]) == rec["curve"][-1]["updates"]
            data[seed, effect] = {
                "home_seconds": float(raw["total_s"]),
                "home_actions": int(raw["total_actions"]),
                "home_updates": int(raw["total_updates"]),
                "hash": sha(file),
            }
    return data


def location(root, seed, task, arm):
    if task == "gravity" and arm.startswith("series"):
        arm = arm.replace("series", "direct")
    return root / str(seed) / task / arm


def checkrun(path, seed, task, arm, expected):
    raw = read(path / "result.json")
    assert (raw["seed"], raw["task"], raw["arm"]) == (seed, task, path.name)
    assert raw["limit"] == (96 if task == "weak" else 8)
    assert raw["adjusted"] == arm.endswith("effect") and raw["source"] == expected
    for name, digest in raw["hashes"].items():
        assert sha(path / name) == digest, path / name
    if expected is not None:
        assert raw["hashes"]["actor-0.safetensors"] == expected
    for name in ("actor-0.safetensors", "actor-8.safetensors"):
        w = load_file(path / name)
        assert sum(v.nbytes for v in w.values()) == 19984
    for n in (4, 8):
        if arm.startswith("sleep"):
            examples = load_file(path / f"memory-{n}.safetensors")["examples"]
            assert (
                examples.shape == (256, 12)
                and examples.nbytes == 6144
                and np.isfinite(examples).all()
            )
    hit = None
    last = raw["curve"][-1]["updates"]
    expected_ticks = [0, 4, 8, 12, 16, *range(24, 97, 8)]
    assert [k["updates"] for k in raw["curve"]] == [
        i for i in expected_ticks if i <= last
    ]
    for row in raw["curve"]:
        ok = scores(row["val"], 20)["land"] >= 0.8
        assert row["pass"] == ok
        if ok and hit is None:
            hit = row["updates"]
    assert hit == raw["selected"]
    assert last == (raw["limit"] if hit is None else max(8, hit))
    assert set(raw["tests"]) == set(
        map(str, [0, 8, last, hit if hit is not None else last])
    )
    assert len(raw["stages"]) == 2 * int(arm.startswith("sleep"))
    return raw


def trials(root, seeds=SEEDS):
    prior = origins()
    students = []
    curves = []
    sleep = []
    for seed in seeds:
        for task in TASKS[1:]:
            for arm in NAMES if task == "weak" else SHORT:
                pos = TASKS.index(task) - 1
                path = location(root, seed, task, arm)
                effect = arm == "effect_to_plain" or (
                    arm.endswith("effect") and arm != "plain_to_effect"
                )
                cost = (
                    prior[seed, effect].copy()
                    if not arm.startswith("scratch")
                    else {
                        "home_seconds": 0.0,
                        "home_actions": 0,
                        "home_updates": 0,
                        "hash": None,
                    }
                )
                origin = cost.pop("hash")
                training = offline = 0.0
                earlier = 0
                if arm.startswith("sleep"):
                    folder = root / str(seed) / "home" / arm
                    data = read(folder / "result.json")
                    assert (
                        data["source"] == origin
                        and sha(folder / "memory.safetensors") == data["memory"]
                    )
                    offline = data["seconds"]
                if arm in SEQUENTIAL:
                    for past in VISITS[:pos]:
                        prev = read(location(root, seed, past, arm) / "result.json")
                        training += prev["cost"]["ppo"]
                        offline += prev["cost"]["sleep"]
                        earlier += 8
                        origin = prev["hashes"]["actor-8.safetensors"]
                if arm == "mixed":
                    folder = root / str(seed) / "mix" / "mixed"
                    data = read(folder / "result.json")
                    assert data["source"] == origin and len(data["seconds"]) == 24
                    training = sum(data["seconds"])
                    earlier = 24
                    for k, v in data["hashes"].items():
                        assert sha(folder / k) == v
                    origin = data["hashes"]["actor-24.safetensors"]
                rec = checkrun(path, seed, task, arm, origin)
                ticks = rec["curve"]
                picked = rec["selected"]
                n = picked if picked is not None else rec["limit"]
                c = one(ticks, updates=n)["cost"]
                c8 = one(ticks, updates=8)["cost"]
                before = scores(rec["tests"]["0"])
                after = scores(rec["tests"]["8"])
                target = scores(rec["tests"][str(n)])
                transfer = cost["home_seconds"] + training + offline
                prefix = {"seed": seed, "task": task, "arm": arm}
                row = {
                    **prefix,
                    **cost,
                    "previous_updates": earlier,
                    "previous_ppo_s": training,
                    "previous_offline_s": offline,
                    "prior_s": transfer,
                    "prior_actions": cost["home_actions"] + 4096 * earlier,
                    "zero": before["land"],
                    "zero_reward": before["reward"],
                    "eight": after["land"],
                    "eight_reward": after["reward"],
                    "eight_limit": after["limit_flights"],
                    "eight_s": c8["ppo"] + c8["sleep"],
                    "eight_sleep_s": c8["sleep"],
                    "passed": int(picked is not None),
                    "immediate": int(picked == 0),
                    "updates": n,
                    "actions": 4096 * n,
                    "ppo_s": c["ppo"],
                    "rollout_s": c["rollout"],
                    "sleep_s": c["sleep"],
                    "new_s": c["ppo"] + c["sleep"],
                    "val_s": c["val"],
                    "total_s": transfer + c["ppo"] + c["sleep"],
                    "total_actions": cost["home_actions"] + 4096 * (earlier + n),
                    "total_updates": cost["home_updates"] + earlier + n,
                    "offline_updates": 128
                    * int(arm.startswith("sleep"))
                    * (earlier // 8)
                    + 64 * len([r for r in rec["stages"] if r["updates"] <= n]),
                    "selected_land": target["land"],
                    "selected_reward": target["reward"],
                    "selected_limit": target["limit_flights"],
                    "actor_bytes": 19984,
                    "source": path.name,
                }
                students.append(row)
                for tick in ticks:
                    ct = tick["cost"]
                    curves.append(
                        {
                            **prefix,
                            "updates": tick["updates"],
                            "pass": int(tick["pass"]),
                            **scores(tick["val"], 20),
                            "seconds": ct["ppo"] + ct["sleep"],
                            "checks": ct["val"],
                        }
                    )
                if rec["stages"]:
                    for stage in rec["stages"]:
                        assert stage["offline"] == 64 and stage["n_prior"] == pos + 1
                    b = scores(rec["stages"][-1]["before"])
                    sleep.append(
                        {
                            **prefix,
                            "notes_bytes": (pos + 2) * 6144,
                            "before": b["land"],
                            "after": after["land"],
                            "difference": after["land"] - b["land"],
                            "before_reward": b["reward"],
                            "after_reward": after["reward"],
                            "seconds": c8["sleep"],
                            "updates": 128,
                        }
                    )
                    if not pos:
                        sibling = read(
                            location(root, seed, task, arm.replace("sleep", "direct"))
                            / "result.json"
                        )
                        assert (
                            sibling["hashes"]["actor-4.safetensors"]
                            == rec["hashes"]["before-4.safetensors"]
                        )
        for arm in ("plain_to_effect", "effect_to_plain"):
            sibling = "direct" if arm == "plain_to_effect" else "direct_effect"
            a, b = [
                read(location(root, seed, "weak", k) / "result.json")
                for k in (arm, sibling)
            ]
            np.testing.assert_array_equal(a["tests"]["0"], b["tests"]["0"])
    return {"trials": students, "curves": curves, "sleep": sleep}


def retention(root, students, seeds=SEEDS):
    out = []
    prior = origins()
    for seed in seeds:
        info = read(root / str(seed) / "retention.json")
        for arm in OLD:
            effect = arm.endswith("effect")
            key = "home_effect" if effect else "home"
            assert info[key]["hash"] == prior[seed, effect]["hash"]
            for moment in ("before", "after"):
                result = info[arm][moment]
                ref = location(root, seed, "weak", arm) / (
                    "actor-0.safetensors"
                    if moment == "before"
                    else "actor-8.safetensors"
                )
                assert result["hash"] == sha(ref)
                for task in TASKS[:-1]:
                    value = scores(result["scores"][task])
                    if task == "home":
                        first = scores(info[key]["scores"]["home"])["land"]
                    elif arm != "mixed":
                        first = one(students, seed=seed, arm=arm, task=task)["eight"]
                    else:
                        first = None
                    out.append(
                        {
                            "seed": seed,
                            "arm": arm,
                            "moment": moment,
                            "task": task,
                            **value,
                            "at_visit": first,
                            "change": None if first is None else value["land"] - first,
                        }
                    )
    return out


def inflight(root, students, retained, seeds=SEEDS):
    calibration = read(root / "calibration.json")
    assert sha(root / "calibration.safetensors") == calibration["sha"]
    assert sum(calibration["actions"]) == 256
    ref = load_file(root / "calibration.safetensors")
    assert ref["keys"].shape == (4, 16, 3) and ref["engines"].shape == (3, 3)
    flights = []
    wiring = []
    for seed in seeds:
        folder = root / str(seed)
        for task in TASKS:
            raw = read(folder / task / "inflight" / "result.json")
            if task == "home":
                home_land = one(
                    retained, seed=seed, task=task, moment="before", arm="series"
                )["at_visit"]
            else:
                home_land = one(students, seed=seed, task=task, arm="direct")["zero"]
            ref_land = (
                one(students, seed=seed, task="weak", arm="series")["zero"]
                if task == "weak"
                else one(retained, seed=seed, task=task, moment="before", arm="series")[
                    "land"
                ]
            )
            choice = np.array(raw["route"]["choice"])
            assert choice.shape == (32,) and np.all((choice >= 0) & (choice < 4))
            known = (
                one(retained, seed=seed, task=task, moment="before", arm="series")[
                    "at_visit"
                ]
                if task != "weak"
                else None
            )
            record = {
                "seed": seed,
                "task": task,
                "home": home_land,
                "last": ref_land,
                "known": known,
                "recognized": float(np.mean(choice == TASKS.index(task)))
                if task != "weak"
                else None,
            }
            for mode in ("brake", "route", "probe"):
                v = scores(raw[mode]["scores"])
                record[mode] = v["land"]
                record[mode + "_return"] = v["reward"]
                record[mode + "_s"] = raw[mode]["seconds"]
            for key in ("16", "64"):
                record["braking_scale_" + key] = float(np.mean(raw["brake"][key]))
            for i, k in enumerate(TASKS[:-1]):
                record["chose_" + k] = int((choice == i).sum())
            flights.append(record)
        raw = read(folder / "wiring/result.json")
        for mode, case in raw.items():
            actual = np.asarray(case["map"])
            predicted = np.asarray(case["infer"]["estimated"])
            assert actual.shape == predicted.shape == (36, 4)
            assert (
                np.all(np.sort(actual, 1) == np.arange(4)) and (actual[:, 0] == 0).all()
            )
            if mode == "shuffle":
                assert (
                    np.unique(actual, axis=0, return_counts=True)[1].tolist() == [6] * 6
                )
            matches = (actual == predicted).all(1)
            np.testing.assert_array_equal(matches, case["infer"]["correct"])
            oracle = scores(raw["normal"]["frozen"]["scores"], 36)["land"]
            row = {
                "seed": seed,
                "mode": mode,
                "recognized": float(matches.mean()),
                "oracle": oracle,
            }
            for learner in ("frozen", "probe", "infer"):
                sc = scores(case[learner]["scores"], 36)
                row[learner] = sc["land"]
                row[learner + "_return"] = sc["reward"]
                row[learner + "_s"] = case[learner]["seconds"]
            wiring.append(row)
    return flights, wiring


def differences(data):
    # One bootstrap row = one training seed. Never resample starts as if
    # they were independent replications of the training algorithm.
    draws = np.random.default_rng(294168).integers(0, len(SEEDS), (20000, len(SEEDS)))

    def paired(x, y, metric, control=None):
        assert {r["seed"] for r in x} == {r["seed"] for r in y} == set(SEEDS)
        a = np.array([mean(take(x, seed=k), metric) for k in SEEDS])
        b = np.array([mean(take(y, seed=k), control or metric) for k in SEEDS])
        diff = a - b
        low, high = np.quantile(diff[draws].mean(1), [0.025, 0.975])
        return {
            "metric": metric,
            "value": a.mean(),
            "baseline": b.mean(),
            "difference": diff.mean(),
            "lo": low,
            "hi": high,
            "higher": int((diff > 0).sum()),
            "tied": int((diff == 0).sum()),
            "lower": int((diff < 0).sum()),
        }

    for task in TASKS[1:]:
        methods = NAMES if task == "weak" else SHORT
        for arm in methods:
            for comp in (
                "scratch",
                "direct",
                "series",
                "series_effect",
                "mixed",
                "direct_effect",
            ):
                if comp not in methods or comp == arm:
                    continue
                a = take(data["trials"], task=task, arm=arm)
                b = take(data["trials"], task=task, arm=comp)
                for metric in (
                    "zero",
                    "eight",
                    "eight_reward",
                    "updates",
                    "new_s",
                    "total_s",
                    "total_actions",
                    "passed",
                    "selected_land",
                ):
                    yield {
                        "task": task,
                        "arm": arm,
                        "reference": comp,
                        **paired(a, b, metric),
                    }
    for arm, comp in (
        ("sleep", "series"),
        ("sleep_effect", "series_effect"),
        ("mixed", "series"),
        ("mixed", "sleep"),
    ):
        for m in ("before", "after"):
            r = take(data["retention"], moment=m)
            yield {
                "task": "retained_" + m,
                "arm": arm,
                "reference": comp,
                **paired(take(r, arm=arm), take(r, arm=comp), "land"),
            }
    for task in TASKS:
        trial = take(data["inflight"], task=task)
        for a, b in [("brake", "home"), ("route", "probe"), ("route", "last")]:
            yield {"task": task, "arm": a, "reference": b, **paired(trial, trial, a, b)}
    for task in TASKS:
        for a, b in (
            ("fixed", "home"),
            ("varied", "fixed"),
            ("varied", "home"),
            ("varied_brake", "varied"),
        ):
            yield {
                "task": "extra_" + task,
                "arm": a,
                "reference": b,
                **paired(
                    take(data["dreams"], task=task, arm=a),
                    take(data["dreams"], task=task, arm=b),
                    "land",
                ),
            }
    for task in ("weak", "side"):
        for ref in ("home", "repeat", "reverse", "mixed", "sleep"):
            yield {
                "task": "order_" + task,
                "arm": "series",
                "reference": ref,
                **paired(
                    take(data["order"], task=task, arm="series"),
                    take(data["order"], task=task, arm=ref),
                    "land",
                ),
            }
    for mode in ("normal", "swap", "shuffle", "combination"):
        trial = take(data["wiring"], mode=mode)
        for b in ("frozen", "probe", "oracle"):
            yield {
                "task": mode,
                "arm": "infer",
                "reference": b,
                **paired(trial, trial, "infer", b),
            }


def analyze(root):
    if (root / "hashes.json").is_file():
        for k, v in read(root / "hashes.json").items():
            assert sha(root / k) == v, k
    data = trials(root)
    data["retention"] = retention(root, data["trials"])
    data["inflight"], data["wiring"] = inflight(root, data["trials"], data["retention"])
    for seed in SEEDS:
        record = read(root / str(seed) / "combination.json")
        assert record["hash"] == sha(
            root / str(seed) / "weak" / "series" / "actor-0.safetensors"
        )
        assert record["seeds"] == list(range(84430000, 84430036))
        actual = np.asarray(record["map"])
        estimated = np.asarray(record["infer"]["estimated"])
        assert np.unique(actual, axis=0, return_counts=True)[1].tolist() == [6] * 6
        correct = (actual == estimated).all(1)
        np.testing.assert_array_equal(correct, record["infer"]["correct"])
        row = {
            "seed": seed,
            "mode": "combination",
            "recognized": float(correct.mean()),
            "oracle": scores(record["oracle"]["scores"], 36)["land"],
        }
        for key in ("frozen", "probe", "infer"):
            values = scores(record[key]["scores"], 36)
            row[key] = values["land"]
            row[key + "_return"] = values["reward"]
            row[key + "_s"] = record[key]["seconds"]
        data["wiring"].append(row)
    data["dreams"] = extra(root)
    data["order"] = order_control(root, data["trials"])
    data["differences"] = list(differences(data))
    return data


def extra(root, seeds=SEEDS):
    results = []
    prior = origins()
    for seed in seeds:
        folder = root / str(seed) / "dreams"
        rec = read(folder / "result.json")
        assert rec["base"] == prior[seed, False]["hash"]
        for name in ("fixed", "varied"):
            info = rec["training"][name]
            assert info["sha"] == sha(folder / (name + ".safetensors"))
            assert len(info["path"]) == 16 and len(info["actions"]) == 16
            assert all(0 < n <= 64 * 32 * 240 for n in info["actions"])
            w = load_file(folder / (name + ".safetensors"))
            assert sum(v.nbytes for v in w.values()) == 19984
        for task, arms in rec["tests"].items():
            assert task in TASKS
            for name, trial in arms.items():
                info = rec["training"].get(name.split("_")[0])
                seconds = 0.0 if info is None else info["seconds"] + info["fold_s"]
                results.append(
                    {
                        "seed": seed,
                        "task": task,
                        "arm": name,
                        "rounds": 16 if info else 0,
                        "synthetic_actions": sum(info["actions"]) if info else 0,
                        "seconds": seconds,
                        "home_plus_search_s": prior[seed, False]["home_seconds"]
                        + seconds,
                        "test_s": trial["seconds"],
                        **scores(trial["scores"]),
                    }
                )
    return results


def order_control(root, students, seeds=SEEDS):
    rows = []
    initial = origins()
    for seed in seeds:
        folder = root / str(seed) / "order"
        for task, arms in read(folder / "test.json").items():
            assert task in ("weak", "side") and set(arms) == {
                "home",
                "repeat",
                "reverse",
                "series",
                "sleep",
                "mixed",
            }
            for name, obs in arms.items():
                if name in ("repeat", "reverse"):
                    rec = read(folder / name / "result.json")
                    assert rec["source"] == initial[seed, False]["hash"]
                    assert len(rec["training_s"]) == 3
                    for k, v in rec["hashes"].items():
                        assert sha(folder / name / k) == v
                    assert obs["hash"] == rec["hashes"]["actor-24.safetensors"]
                    if name == "reverse":
                        assert rec["hashes"]["actor-8.safetensors"] == sha(
                            root / str(seed) / "both/direct/actor-8.safetensors"
                        )
                    seconds = sum(rec["training_s"])
                elif name == "home":
                    assert obs["hash"] == initial[seed, False]["hash"]
                    seconds = 0.0
                else:
                    assert obs["hash"] == sha(
                        root / str(seed) / "weak" / name / "actor-0.safetensors"
                    )
                    run = one(students, task="weak", arm=name, seed=seed)
                    seconds = run["previous_ppo_s"] + run["previous_offline_s"]
                rows.append(
                    {
                        "task": task,
                        "arm": name,
                        "seed": seed,
                        "extra_updates": 24 if name != "home" else 0,
                        "practice_s": seconds,
                        "total_s": seconds + initial[seed, False]["home_seconds"],
                        "test_s": obs["test_s"],
                        **scores(obs["scores"]),
                    }
                )
    return rows
