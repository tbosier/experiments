"""Check raw attempts, replay actor computations in NumPy and summarize costs."""

import argparse
import csv
import hashlib
import json
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np


def load_weights(root, checkpoint):
    with np.load(root / f"{checkpoint}.npz") as saved:
        a, b = saved["0.weight"], saved["2.weight"]
    assert a.shape == (16, 2) and b.shape == (2, 16)
    assert a.dtype == b.dtype == np.float32
    assert np.isfinite(a).all() and np.isfinite(b).all()
    return a, b


def verify_actions(root, key, checkpoint, errors, commands):
    obs = errors[:, :-1, 1:] * 10
    if key == "frozen_error":
        obs = np.broadcast_to(obs[:, :1], obs.shape)
    if key == "proportional":
        assert checkpoint is None
        raw = np.stack([2 * obs[:, :, 1], -1.5 * obs[:, :, 0]], axis=2)
    else:
        a, b = load_weights(root, checkpoint)
        raw = np.tanh(obs @ a.T) @ b.T
    np.testing.assert_allclose(commands, np.tanh(raw), atol=2e-6, rtol=2e-6)


def audit(root, extended):
    row = json.loads((root / "metrics.json").read_text())
    assert row["seed"] == int(root.name)
    for name, digest in row["sha256"].items():
        assert (
            digest
            == hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        )
    assert row["controls_per_episode"] == 14 and row["episodes_per_update"] == 128
    assert row["hold_samples"] == 3 and row["tolerance_m"] == 0.02
    assert row["ticks_per_control"] == 50 and row["physics_dt"] == 0.002
    for name, arm in row["training"].items():
        n = 16 if name == "scratch" else 8
        assert arm["updates"] == len(arm["seconds"]) == len(arm["reward"]) == n
        assert arm["raw_actor_bytes"] == 256 and arm["raw_critic_bytes"] == 644
        for step in range(0, n + 1, 2):
            checkpoint = f"{name}-{step}"
            load_weights(root, checkpoint)
            assert (root / f"{checkpoint}.npz").stat().st_size == arm[
                "actor_file_bytes"
            ]
        if name != "source":
            checks = arm["validation"]
            assert [c["update"] for c in checks] == list(range(0, n + 1, 2))
            first = next((c["update"] for c in checks if c["successes"] >= 116), None)
            assert first == arm["first_pass"]
            assert arm["tested_selection"] == f"{name}_{n if first is None else first}"
    for prior, start in zip(
        load_weights(root, "source-8"), load_weights(root, "transfer-0"), strict=True
    ):
        np.testing.assert_array_equal(prior, start)
    with np.load(root / "trials.npz") as trials:
        near = trials["source_errors"][:, 0]
        far = trials["transfer_0_errors"][:, 0]
        assert np.abs(near[:, 1:]).max() <= 0.100001
        assert np.abs(far[:, 1:]).min() >= 0.104999
        assert np.abs(far[:, 1:]).max() <= 0.165001
        assert np.all(near[:, 0] == 0) and np.all(far[:, 0] == 0)
        audit_trials(root, trials, row["test"], near, far)
    if extended:
        add_extension(root / "extended", row, near, far)
    return row


def audit_trials(root, trials, tests, near, far):
    for key, test in tests.items():
        if key.endswith("_retention"):
            expected = key.removesuffix("_retention") + "-8"
        elif key.startswith(("scratch_", "transfer_")):
            expected = key.replace("_", "-")
        else:
            expected = None if key == "proportional" else "source-8"
        assert expected == test["checkpoint"]
        errors = trials[key + "_errors"]
        assert trials[key + "_commands"].shape == (128, 14, 2)
        assert errors.shape == (128, 15, 3) and np.isfinite(errors).all()
        small = key in ("source", "reduced_only") or key.endswith("_retention")
        np.testing.assert_array_equal(errors[:, 0], near if small else far)
        verify_actions(root, key, test["checkpoint"], errors, trials[key + "_commands"])
        dist = np.linalg.norm(errors, axis=2)
        passed = (dist[:, -3:] <= 0.02).all(axis=1)
        np.testing.assert_array_equal(passed, trials[key + "_passed"])
        assert passed.sum() == test["successes"]
        np.testing.assert_allclose(
            dist[:, -1].mean() * 1000, test["mean_final_mm"], atol=1e-4
        )


def add_extension(root, row, near, far):
    extra = json.loads((root / "metrics.json").read_text())
    for name, digest in extra["sha256"].items():
        assert (
            digest
            == hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        )
    assert extra["seed"] == row["seed"] and extra["gpu"] == row["gpu"]
    assert extra["updates"] == len(extra["seconds"]) == len(extra["reward"]) == 48
    checks = extra["validation"]
    assert [c["update"] for c in checks] == list(range(0, 49, 2))
    first = next((c["update"] for c in checks if c["successes"] >= 116), None)
    assert first == extra["first_pass"]
    assert extra["tested_selection"] == f"scratch_{48 if first is None else first}"
    for a, b in zip(
        load_weights(root, "scratch-0"),
        load_weights(root.parent, "scratch-0"),
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)
    with np.load(root / "trials.npz") as trials:
        audit_trials(root, trials, extra["test"], near, far)
    extra["tested_selection"] = extra["tested_selection"].replace("scratch", "extended")
    row["training"]["extended"] = extra
    row["test"].update(
        {k.replace("scratch", "extended"): v for k, v in extra["test"].items()}
    )


def summarize(row, arm, endpoint):
    current = row["training"][arm]
    passed = current["first_pass"]
    selected = endpoint == "selected"
    n = (
        (current["updates"] if passed is None else passed)
        if selected
        else int(endpoint)
    )
    prior = 8 if arm == "transfer" else 0
    before = sum(row["training"]["source"]["seconds"]) if prior else 0
    after = sum(current["seconds"][:n])
    checks = sum(c["seconds"] for c in current["validation"] if c["update"] <= n)
    test = row["test"][f"{arm}_{n}"]
    return {
        "seed": row["seed"],
        "arm": arm,
        "endpoint": endpoint,
        "passed": passed is not None and passed <= n,
        "prior_updates": prior,
        "new_updates": n,
        "total_updates": prior + n,
        "new_controls": n * 1792,
        "total_controls": (prior + n) * 1792,
        "total_physics_steps": (prior + n) * 89600,
        "prior_s": round(before, 6),
        "new_s": round(after, 6),
        "total_s": round(before + after, 6),
        "checks_s": round(checks, 6),
        "test_s": round(test["seconds"], 6),
        "test_passes": test["successes"],
        "test_mean_final_mm": round(test["mean_final_mm"], 4),
    }


def report(rows, outfile):
    fixed = [
        summarize(row, arm, endpoint)
        for row in rows
        for arm in ("scratch", "transfer")
        for endpoint in ["selected", "0", "4", "8"]
        + (["16"] if arm == "scratch" else [])
    ]
    extended = "extended" in rows[0]["training"]
    if extended:
        fixed += [
            summarize(r, "extended", endpoint)
            for r in rows
            for endpoint in ["selected", "16", "48"]
        ]
    with outfile.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fixed[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(fixed)
    print(
        f"{len(rows)} seeds, {128 * len(rows)} held-out reaching attempts per condition"
    )
    for key in sorted(set.intersection(*(set(row["test"]) for row in rows))):
        tests = [r["test"][key] for r in rows]
        print(
            key,
            sum(t["successes"] for t in tests),
            "mean final mm",
            round(mean(t["mean_final_mm"] for t in tests), 3),
        )
    endpoints_by_arm = {
        "scratch": ["selected", "8", "16"],
        "transfer": ["selected", "8"],
    }
    if extended:
        endpoints_by_arm["extended"] = ["selected", "16", "48"]
    for arm, endpoints in endpoints_by_arm.items():
        for endpoint in endpoints:
            cells = [r for r in fixed if r["arm"] == arm and r["endpoint"] == endpoint]
            summaries = {
                key: round(mean(c[key] for c in cells), 4)
                for key in [
                    "new_updates",
                    "total_updates",
                    "new_controls",
                    "total_controls",
                    "total_physics_steps",
                    "prior_s",
                    "new_s",
                    "total_s",
                    "checks_s",
                    "test_mean_final_mm",
                ]
            }
            print(
                arm,
                endpoint,
                "qualified",
                sum(c["passed"] for c in cells),
                "test",
                sum(c["test_passes"] for c in cells),
                summaries,
            )
    if extended:
        for k in ["total_updates", "total_s", "test_passes"]:
            source = [
                r[k]
                for r in fixed
                if r["endpoint"] == "selected" and r["arm"] == "transfer"
            ]
            scratch = [
                r[k]
                for r in fixed
                if r["endpoint"] == "selected" and r["arm"] == "extended"
            ]
            values = [a - b for a, b in zip(scratch, source, strict=True)]
            if k == "test_passes":
                values = [v * 100 / 128 for v in values]
                k = "test success percentage points"
            if len(values) == 6:
                draws = np.array(list(product(values, repeat=6))).mean(axis=1)
                print(
                    "Paired scratch minus transfer",
                    k,
                    mean(values),
                    np.quantile(draws, [0.025, 0.975]),
                )
        for row in rows:
            original, extra = (row["training"][k] for k in ("scratch", "extended"))
            print(
                row["seed"],
                "max change on paired validation checks through 16",
                max(
                    abs(c["successes"] - e["successes"])
                    for c, e in zip(
                        original["validation"], extra["validation"][:9], strict=True
                    )
                ),
                "max training reward change",
                max(
                    abs(a - b)
                    for a, b in zip(
                        original["reward"], extra["reward"][:16], strict=True
                    )
                ),
            )
        total_times([r["training"]["extended"] for r in rows], True)
    total_times(rows, False)


def total_times(rows, extended):
    arms = (
        rows
        if extended
        else [
            r["training"][key]
            for r in rows
            for key in ("source", "scratch", "transfer")
        ]
    )
    print("Follow-up" if extended else "Original", "timing sums")
    print("setup", sum(r["setup_including_one_warmup_update_s"] for r in rows))
    print("train", sum(sum(a["seconds"]) for a in arms))
    print("checks", sum(c["seconds"] for a in arms for c in a["validation"]))
    print(
        "test",
        sum(
            t["seconds"]
            for r in rows
            for k, t in r["test"].items()
            if not k.startswith("extended")
        ),
    )
    print("total", sum(r["wall_s"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--seeds", type=int, nargs="+", default=range(301, 307))
    parser.add_argument("--out", type=Path, default=Path("trials.csv"))
    parser.add_argument("--initial-only", action="store_true")
    args = parser.parse_args()
    report(
        [audit(args.root / str(s), not args.initial_only) for s in args.seeds], args.out
    )
