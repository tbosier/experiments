"""Independent analysis of the archived policies. No GPU or Box2D required."""

import design as d
import numpy as np
from safetensors.numpy import load_file

NAMES = {
    "scratch": "Scratch PPO",
    "effect": "Scratch effect PPO",
    "plain_plain": "PPO → PPO",
    "effect_effect": "Effect → effect",
    "plain_effect": "PPO → effect",
    "effect_plain": "Effect → PPO",
}
LESSONS = ("steering", "throttle")


def take(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def avg(rows, name):
    return float(np.mean([r[name] for r in rows]))


def folder_for(root, seed, arm):
    if arm == "scratch":
        return d.baseline(root) / f"scratch-{seed}"
    own = root / str(seed) / arm
    if own.exists() or arm == "effect":
        return own
    before, after = arm.split("_")
    partner = (
        root / str(seed) / (before + "_" + ("effect" if after == "plain" else "plain"))
    )
    rec = d.read(partner / "result.json")
    assert len(rec["curve"]) == 1 and rec["curve"][0]["pass"]
    return partner


def outcome(scores):
    x = np.asarray(scores)
    assert x.shape == (50, 3) and np.isfinite(x).all()
    return float(x[:, 0].mean()), float(x[:, 2].mean())


def data(root):
    if (root / "hashes.json").exists():
        for k, v in d.read(root / "hashes.json").items():
            assert d.sha(root / k) == v, k
    meta = d.read(root / "env.json")
    previous = d.read(d.baseline(root) / "config.json")
    for old, k in [
        ("validation", "val"),
        ("confirmation", "confirm"),
        ("test", "test"),
        ("device", "device"),
        ("torch", "torch"),
        ("gymnasium", "gym"),
        ("box2d", "box2d"),
    ]:
        assert meta[k] == previous[old]
    assert (
        previous["batch"] == d.BLOCK
        and previous["limit"] == d.CAP * d.BLOCK
        and previous["stride"] == d.BLOCK * d.CHECK
    )
    rows, checks, controls, lessons, physical = [], [], [], [], []
    for seed in d.SEEDS:
        prices = {}
        half = {}
        for kind in d.LEARNERS:
            path = root / str(seed) / ("drill_" + kind)
            info = d.read(path / "result.json")
            for name, h in info["files"].items():
                assert d.sha(path / name) == h
            prices[kind] = sum(info["times"].values())
            half[kind] = outcome(d.read(path / "half-test.json"))
        for name in LESSONS:
            for kind in d.LEARNERS:
                path = root / str(seed) / ("drill_" + kind)
                with np.load(path / (name + ".npz")) as z:
                    score = z["scores"].mean(1, dtype=np.float64)
                    seconds = np.r_[0.0, z["seconds"].cumsum()]
                    assert len(score) == 7 and len(seconds) == 25
                    if kind == "plain":
                        initial = score[0]
                        target = initial + 0.9 * (score[-1] - initial)
                    assert initial == score[0]
                    for i, v in enumerate(score):
                        controls.append(
                            {
                                "seed": seed,
                                "method": kind,
                                "skill": name,
                                "updates": 4 * i,
                                "seconds": seconds[4 * i],
                                "return": v,
                            }
                        )
                    for label, curve, stride in [
                        ("planned", score, 4),
                        ("dense", fine(path, name, z["scores"]), 1),
                    ]:
                        hit = curve >= target
                        tick = int(stride * hit.argmax()) if hit.any() else d.PRACTICE
                        lessons.append(
                            {
                                "seed": seed,
                                "method": kind,
                                "skill": name,
                                "check": label,
                                "target": target,
                                "pass": int(hit.any()),
                                "updates": tick,
                                "actions": tick * d.SHORT,
                                "seconds": seconds[tick],
                                "end": score[-1],
                            }
                        )
                    if kind == "effect":
                        physical.extend(response(seed, name, z["effects"]))
        baseline = d.read(folder_for(root, seed, "scratch") / "result.json")
        for arm in d.ARMS:
            folder = folder_for(root, seed, arm)
            rec = d.read(folder / "result.json")
            assert rec["seed"] == seed
            prior = arm.split("_")[0] if "_" in arm else None
            if arm != "scratch":
                assert rec["arm"] == folder.name
                source = (
                    root / str(seed) / ("drill_" + prior) / "combined.safetensors"
                    if prior
                    else folder_for(root, seed, "scratch") / "actor-0.safetensors"
                )
                assert d.sha(source) == rec["source"]
                for k, v in rec["files"].items():
                    assert d.sha(folder / k) == v
                if not prior:
                    np.testing.assert_array_equal(
                        baseline["curve"][0]["val"], rec["curve"][0]["val"]
                    )
                    physical.extend(
                        response(
                            seed,
                            "landing",
                            load_file(folder / "effects.safetensors")["effect"],
                        )
                    )
            series = rec["curve"]
            for i, pt in enumerate(series):
                steps = pt["updates"] if arm != "scratch" else pt["actions"] // d.BLOCK
                assert i * d.CHECK == steps
                valid = float(np.mean(pt["val"], axis=0)[0])
                confirm = (
                    None
                    if pt["confirm"] is None
                    else float(np.mean(pt["confirm"], axis=0)[0])
                )
                assert (confirm is not None) == (valid >= 200)
                assert pt["pass"] == (confirm is not None and confirm >= 200)
                assert not pt["pass"] or i == len(series) - 1
                checks.append(
                    {
                        "seed": seed,
                        "arm": arm,
                        "updates": steps,
                        "validated": valid,
                        "confirmed": confirm,
                        "passed": int(pt["pass"]),
                        "training_s": pt["train_s"],
                        "validation_s": pt["check_s"],
                    }
                )
            end = series[-1]
            assert end["pass"] or steps == d.CAP
            saved = load_file(folder / end["file"])
            weights = sum(v.nbytes for v in saved.values())
            assert weights == 19984
            ret, land = outcome(end["test"] if arm == "scratch" else rec["test"])
            prior_n = 2 * d.PRACTICE if prior else 0
            prior_s = prices[prior] if prior else 0.0
            rows.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "passed": int(end["pass"]),
                    "immediate": int(steps == 0),
                    "prior_updates": prior_n,
                    "prior_actions": prior_n * d.SHORT,
                    "prior_s": prior_s,
                    "updates": steps,
                    "actions": steps * d.BLOCK,
                    "total_updates": steps + prior_n,
                    "total_actions": steps * d.BLOCK + prior_n * d.SHORT,
                    "training_s": end["train_s"],
                    "rollout_s": end["rollout_s"],
                    "total_s": end["train_s"] + prior_s,
                    "validation_s": end["check_s"],
                    "including_checks_s": end["check_s"] + end["train_s"] + prior_s,
                    "test_return": ret,
                    "land": land,
                    "half_land": half[prior][1] if prior else None,
                    "weights": weights,
                    "source": folder.name,
                }
            )
    return {
        "trials": rows,
        "curves": checks,
        "drills": lessons,
        "drill_curves": controls,
        "responses": physical,
    }


def fine(folder, name, recorded):
    with np.load(folder / "fine.npz") as z:
        x = z[name]
    np.testing.assert_array_equal(x[::4], recorded)
    return x.mean(1, dtype=np.float64)


def response(seed, name, est):
    assert np.isfinite(est).all()
    for i, block in enumerate(est):
        for act, vector in enumerate(block.mean(0), start=1):
            yield {
                "seed": seed,
                "task": name,
                "update": i + 1,
                "action": act,
                "vx": vector[0],
                "vy": vector[1],
                "spin": vector[2],
            }


def differences(rows):
    rng = np.random.default_rng(77399)
    for arm, ref in [
        ("effect", "scratch"),
        ("effect_effect", "plain_plain"),
        ("plain_plain", "scratch"),
        ("effect_effect", "scratch"),
        ("plain_effect", "plain_plain"),
        ("effect_effect", "effect_plain"),
        ("effect_plain", "plain_plain"),
        ("effect_effect", "plain_effect"),
    ]:
        x, y = take(rows, arm=arm), take(rows, arm=ref)
        assert [p["seed"] for p in x] == [p["seed"] for p in y] == list(d.SEEDS)
        for sample in ("all", "joint_pass"):
            pairs = [
                (a, b)
                for a, b in zip(x, y, strict=True)
                if sample == "all" or (a["passed"] and b["passed"])
            ]
            if not pairs:
                continue
            idx = rng.integers(0, len(pairs), (20000, len(pairs)))
            for key in (
                "updates",
                "actions",
                "total_actions",
                "training_s",
                "total_s",
                "including_checks_s",
                "test_return",
                "land",
                "immediate",
                "passed",
            ):
                dif = np.array([a[key] - b[key] for a, b in pairs])
                lo, hi = np.quantile(dif[idx].mean(1), [0.025, 0.975])
                yield {
                    "arm": arm,
                    "ref": ref,
                    "sample": sample,
                    "n": len(pairs),
                    "metric": key,
                    "mean": np.mean([a[key] for a, _ in pairs]),
                    "baseline": np.mean([b[key] for _, b in pairs]),
                    "difference": dif.mean(),
                    "low": lo,
                    "high": hi,
                    "lower": (dif < 0).sum(),
                    "equal": (dif == 0).sum(),
                    "higher": (dif > 0).sum(),
                }


def fresh(root):
    rows = []
    for seed in range(1901, 1917):
        for learner in d.LEARNERS:
            folder = root / "holdout" / str(seed) / learner
            rec = d.read(folder / "result.json")
            assert rec["seed"] == seed and rec["method"] == learner
            assert rec["starts"] == list(range(9734901, 9734951))
            for k, v in rec["files"].items():
                assert d.sha(folder / k) == v
            for n, label in ((12, "half"), (24, "full")):
                cost = 0
                for skill in LESSONS:
                    with np.load(folder / (skill + ".npz")) as z:
                        cost += z["seconds"][:n].sum()
                m, won = outcome(rec["tests"][label])
                rows.append(
                    {
                        "seed": seed,
                        "kind": learner,
                        "stage": label,
                        "lesson_updates": n * 2,
                        "actions": n * 2 * d.SHORT,
                        "training_s": cost,
                        "test_return": m,
                        "land": won,
                    }
                )
    return rows


def early_delta(records):
    ids = np.random.default_rng(91243).integers(0, 16, (20000, 16))
    for stage in ("half", "full"):
        x = take(records, kind="effect", stage=stage)
        y = take(records, kind="plain", stage=stage)
        for metric in ("land", "test_return", "training_s"):
            gap = np.array([u[metric] - v[metric] for u, v in zip(x, y, strict=True)])
            low, high = np.quantile(gap[ids].mean(1), [0.025, 0.975])
            yield {
                "stage": stage,
                "metric": metric,
                "effect": avg(x, metric),
                "plain": avg(y, metric),
                "difference": gap.mean(),
                "low": low,
                "high": high,
                "higher": (gap > 0).sum(),
                "equal": (gap == 0).sum(),
                "lower": (gap < 0).sum(),
            }
