"""Offline audit and summaries. Requires only Python and NumPy."""

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SIDES = {"left_off": 1, "right_off": 2, "left_25": 1, "right_25": 2}
NAMES = {
    "unchanged": "Unchanged",
    "passive": "Passive",
    "probe": "Test and use response",
    "ignore": "Test and ignore",
    "retain": "Test and keep passive choice",
    "oracle": "Oracle",
}


def verify(dev, data):
    meta = json.loads((data / "test.json").read_text())
    calibration = json.loads((dev / "development.json").read_text())
    assert not meta["smoke"]
    assert meta["detector"] == calibration["detector"]
    assert meta["actors"] == calibration["actors"]
    assert meta["selected"] == calibration["selected"]
    assert len({s + d for s in meta["seeds"] for d in meta["streams"].values()}) == 18
    assert len(meta["seeds"]) == 6
    curve = calibration["curve"]
    admissible = [c for c in curve if max(c["healthy_fp"], c["early"]) <= 0.01]
    optimum = max(
        admissible or curve,
        key=lambda c: (
            c["timely"],
            -c["healthy_fp"],
            -c["early"],
            -c["streak"],
            c["cutoff"],
        ),
    )
    assert len(curve) == 24 and optimum == meta["selected"]
    for path, digest in [
        (dev / "detector.safetensors", meta["detector"]),
        (data / "trials.npz", meta["archive_sha256"]),
    ]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    for s, size, digest in meta["actors"]:
        actor = ROOT.parent / f"results/walk/{s}/from_mixed/160.safetensors"
        assert actor.stat().st_size == size
        assert hashlib.sha256(actor.read_bytes()).hexdigest() == digest
    with np.load(data / "trials.npz") as z:
        raw = z["raw"]
    assert raw.shape == (6, 10, 512, 6, 17)
    assert np.isfinite(raw).all()
    v = {k: raw[..., i] for i, k in enumerate(meta["fields"])}
    # Check onsets and kicks against the seeded draw for every policy, scene and actor.
    for i, s in enumerate(meta["seeds"]):
        rng = np.random.default_rng([meta["streams"]["test"] + s, 2731])
        low, high = meta["onset"]
        t = rng.integers(low, high + 1, meta["sample"])
        signs = rng.choice([-1.0, 1.0], meta["sample"])
        assert (v["onset"][i] == t[None, :, None]).all()
        assert (v["extra_shove"][i, :, :, :5] == 0).all()
        assert np.allclose(v["extra_shove"][i, :, :, 5], meta["extra_shove"] * signs)
    assert np.array_equal(v["first_fall"] >= 0, v["fall"] == 1)
    assert np.array_equal(v["max_lateral"] > 0.75, v["outside"] == 1)
    assert np.array_equal(
        v["pass"] == 1,
        (v["distance"] >= 2.5)
        & (v["feet"] >= 3)
        & (v["outside"] == 0)
        & (v["fall"] == 0),
    )
    assert np.array_equal(v["alarm"] >= 0, v["alarm_side"] != 0)
    for event in ("alarm", "decision"):
        assert ((v["first_fall"] < 0) | (v[event] < v["first_fall"])).all()
    for j, arm in enumerate(meta["arms"]):
        r = {k: a[:, j] for k, a in v.items()}
        known = arm == "oracle"
        code = arm.removeprefix("early_")
        pulse = code in ["probe", "ignore", "retain"]
        alarm = r["alarm"] >= 0
        complete = r["decision"] >= 0
        if code in ["unchanged", "oracle"]:
            assert not alarm.any()
        if known:
            side = np.array([SIDES.get(c, 0) for c in meta["scenes"]])
            active = (r["first_fall"] < 0) | (r["first_fall"] > r["onset"])
            assert np.array_equal(r["decision_side"], np.where(active, side, 0))
            assert (r["decision"][complete] == r["onset"][complete]).all()
        else:
            assert (r["confidence"][alarm] >= meta["selected"]["cutoff"]).all()
            assert (r["decision_side"][~complete] == 0).all()
            assert (
                r["decision"][complete] == r["alarm"][complete] + 2 * int(pulse)
            ).all()
        if pulse:
            assert (r["pulses"][complete] == 2).all()
            assert (r["pulses"][~alarm] == 0).all()
            assert (r["pulses"] <= 2).all()
        else:
            assert (r["pulses"] == 0).all()
        if code in ("unchanged", "ignore"):
            assert (r["decision_side"] == 0).all()
        if code in ("passive", "retain"):
            assert np.array_equal(
                r["alarm_side"][complete], r["decision_side"][complete]
            )
        if code == "probe":
            l, h = r["left_response"], r["right_response"]
            predicted = np.where(
                (h < 5) & (l > h + 2), 2, np.where((l < 5) & (h > l + 2), 1, 0)
            )
            assert np.array_equal(predicted[complete], r["decision_side"][complete])
    return v, meta, calibration


def metrics(x, arm, scene, ms):
    target = SIDES.get(scene)
    alarm = x["alarm"] >= 0
    pre = alarm & (x["alarm"] <= x["onset"])
    delay = x["decision"] - x["onset"]
    code = arm.removeprefix("early_")
    possible = target is not None and code not in ("unchanged", "ignore")
    if possible:
        valid = x["decision_side"] == target
        if arm != "oracle":
            valid &= alarm & ~pre
        lag = delay[valid] * ms
    else:
        valid = np.zeros_like(alarm)
        lag = []
    return {
        "n": alarm.size,
        "pass_pct": 100 * x["pass"].mean(dtype=float),
        "fall_pct": 100 * x["fall"].mean(dtype=float),
        "distance_m": x["distance"].mean(dtype=float),
        "alarm_pct": 100 * alarm.mean(),
        "premature_pct": 100 * pre.mean() if target else None,
        "tested_pct": 100 * (x["pulses"] > 0).mean(),
        "declared_pct": 100 * (x["decision_side"] > 0).mean(),
        "reflected_pct": 100 * (x["decision_side"] == 2).mean(),
        "correct_pct": 100 * valid.mean() if possible else None,
        "correct_200ms_pct": 100 * (valid & (delay * ms <= 200)).mean()
        if possible
        else None,
        "correct_n": int(valid.sum()) if possible else None,
        "median_ms": np.median(lag) if len(lag) else None,
        "p90_ms": np.percentile(lag, 90) if len(lag) else None,
    }


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(
            [
                {
                    k: round(float(v), 5) if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
                for row in rows
            ]
        )


def brief(x):
    return "—" if x is None else f"{x:.2f}%"


def main(dev, data, out):
    v, cfg, cal = verify(dev, data)
    out.mkdir(exist_ok=True, parents=True)
    all_rows = []
    each = []
    timing = []
    by = {}
    n = 6
    for idx, scene in enumerate(cfg["scenes"]):
        for j, arm in enumerate(cfg["arms"]):
            vals = {k: a[:, j, :, idx] for k, a in v.items()}

            def reduce(data, arm=arm, scene=scene):
                return {
                    "scene": scene,
                    "method": arm,
                    **metrics(data, arm, scene, cfg["step_s"] * 1000),
                }

            row = reduce(vals)
            all_rows.append(row)
            by[scene, arm] = row
            for i, s in enumerate(cfg["seeds"]):
                each.append({"actor": s, **reduce({k: a[i] for k, a in vals.items()})})
            if scene in SIDES:
                for first, last in [(20, 69), (70, 119), (120, 165)]:
                    keep = (vals["onset"] >= first) & (vals["onset"] <= last)
                    timing.append(
                        {
                            "first_step": first,
                            "last_step": last,
                            **reduce({k: a[keep] for k, a in vals.items()}),
                        }
                    )
    write_csv(out / "summary.csv", all_rows)
    write_csv(out / "by_actor.csv", each)
    write_csv(out / "by_onset.csv", timing)
    draws = np.array(list(itertools.product(range(n), repeat=n)))
    lines = [
        "# Held-out walking and diagnosis",
        "",
        "[Design](PLAN.md) · [All conditions](summary.csv) · [By actor](by_actor.csv) · [By onset](by_onset.csv) · [Raw trials](heldout/trials.npz)",
        "",
        "Each row uses 512 new starts for each of six actors. Times are conditional on choosing the correct side before falling and after the event. The oracle can act at onset. A dash means the policy never selects a side or the robot is healthy.",
        "",
    ]
    for scene in ("right_off", "left_off", "right_25", "left_25", "healthy", "shove"):
        label = {"healthy": "Healthy", "shove": "Healthy with extra push"}.get(scene)
        if not label:
            side, power = scene.split("_")
            label = (
                side.title()
                + " front knee "
                + ("off" if power == "off" else "at 25% strength")
            )
        lines.extend(
            [
                f"## {label}",
                "",
                "| Method | Pass | Fall | Forward m | Trigger | Declared fault | Reflected | Correct side | Median ms | P90 ms |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arm in cfg["arms"]:
            r = by[scene, arm]
            name = NAMES[arm.removeprefix("early_")]
            if arm.startswith("early_"):
                name = "One vote, " + name.lower()
            cols = [
                name,
                brief(r["pass_pct"]),
                brief(r["fall_pct"]),
                f"{r['distance_m']:.2f}",
            ]
            cols.extend(
                brief(r[key + "_pct"])
                for key in ("alarm", "declared", "reflected", "correct")
            )
            cols.extend(
                "—" if r[k] is None else f"{r[k]:.0f}" for k in ("median_ms", "p90_ms")
            )
            lines.append("| " + " | ".join(cols) + " |")
        lines.append("")
    lines.extend(
        [
            "## Paired change in walking success",
            "",
            "Differences in percentage points for a disabled front right motor. Intervals resample all six actor means together in every possible order with replacement. The detector and training conditions are fixed.",
            "",
            "| Comparison | Mean | Paired 95% interval | Actor wins |",
            "|---|---:|---:|---:|",
        ]
    )
    steps = (
        v["pass"][:, :, :, cfg["scenes"].index("right_off")].mean(2, dtype=float) * 100
    )
    methods = cfg["arms"]
    for left, right in [
        ("passive", "unchanged"),
        ("probe", "unchanged"),
        ("probe", "passive"),
        ("probe", "ignore"),
        ("probe", "retain"),
        ("early_passive", "passive"),
        ("early_probe", "early_passive"),
        ("early_probe", "early_retain"),
        ("oracle", "passive"),
    ]:
        delta = steps[:, methods.index(left)] - steps[:, methods.index(right)]
        low, high = np.quantile(delta[draws].mean(1), [0.025, 0.975])
        lines.append(
            f"| {left} minus {right} | {delta.mean():+.2f} | [{low:+.2f}, {high:+.2f}] | {(delta > 0).sum()}/6 |"
        )
    raw_bytes = sum(a.nbytes for a in v.values())
    lines.extend(
        [
            "",
            "## Time and storage",
            "",
            f"On {cfg['gpu']}, collecting training transitions took {cal['collect_s']:.2f} s, supervised fitting took {cal['fit_s']:.2f} s and calibration took {cal['calibrate_s']:.2f} s. Development took {cal['total_s']:.2f} s overall. The test process spent {cfg['setup_s']:.2f} s on setup and {cfg['rollout_s']:.2f} s on synchronized simulation across {v['pass'].size:,} episodes ({250 * v['pass'].size:,} actions). Total test time was {cfg['total_s']:.2f} s. These totals exclude imports and waiting for the GPU lock. All arms run the monitor kernels, including controls, so these timings describe the whole benchmark.",
            "",
            f"The six reused actor files total {sum(r[1] for r in cfg['actors']):,} bytes. The detector with normalization occupies {cal['bytes']:,} bytes. Per-trial arrays use {raw_bytes:,} bytes before compression and {cfg['archive_bytes']:,} bytes as saved. Peak PyTorch allocations were {cal['peak_torch_bytes']:,} bytes during development and {cfg['peak_torch_bytes']:,} bytes during testing. Warp allocations are separate.",
            "",
        ]
    )
    (out / "RESULTS.md").write_text("\n".join(lines))
    print("Validated", v["pass"].size, "episodes.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dev", type=Path, default=ROOT / "development")
    p.add_argument("--data", type=Path, default=ROOT / "heldout")
    p.add_argument("--out", type=Path, default=ROOT)
    args = p.parse_args()
    main(args.dev, args.data, args.out)
