"""Audit all paired trials and recompute the summary without Torch or MuJoCo."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

HERE = Path(__file__).resolve().parent
LABELS = {
    "plain": "Flat, no foot bonus",
    "level": "Flat",
    "mixed": "Varied",
    "scratch": "Scratch",
    "from_level": "Flat first",
    "from_mixed": "Varied first",
}
PICKS = np.array(list(product(range(6), repeat=6)))


def save_csv(out, name, rows):
    with (out / f"{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(path):
    return json.loads(path.read_text())


def stats(trial, ep):
    assert ep.shape == (512, 6) and np.isfinite(ep).all()
    distance, fall, outside, legs, passed, bump = ep.T
    actual = (fall == 0) & (outside == 0) & (distance >= 2.5) & (legs >= 3)
    assert np.array_equal(passed, actual) and np.array_equal(outside, bump > 0.75), (
        trial
    )
    return float(passed.mean())


def collect(root, study, trials, curves):
    base = root / study
    sys = read(base / "system.json")
    assert sys["parameters"] == 24716
    seeds = list(range(51, 57) if study == "walk" else range(61, 67))
    assert sys["seeds"] == seeds
    for seed in seeds:
        folder = base / str(seed)
        for name in LABELS if study == "walk" else ("mixed", "scratch", "from_mixed"):
            path = folder / name
            d = read(path / "run.json")
            assert d["seed"] == seed and d["name"] == name
            steps = d["steps_per_update"]
            assert steps == 65536 and len(d["learning"]) == d["budget"]
            checks = d["checks"]
            assert [c["n"] for c in checks] == list(range(0, d["budget"] + 1, 16))
            assert all(0 <= c["passed"] <= 256 and c["limits"] >= 0 for c in checks)
            first = next((c["n"] for c in checks if c["passed"] >= 231), None)
            assert first == d["first"]
            n = d["budget"] if first is None else first
            assert n == d["charged"]
            active = [c for c in checks if c["n"] <= n]
            seconds = active[-1]["seconds"]
            val = sum(c["validation"] for c in active)
            prior_time = prior_checks = prior_steps = 0
            if d["prior"]:
                source = folder / d["prior"]
                src = read(source / "run.json")
                prior_steps = src["budget"]
                prior_time = src["checks"][-1]["seconds"]
                prior_checks = sum(c["validation"] for c in src["checks"])
                original = load_file(source / f"{prior_steps}.safetensors")
                initial = load_file(path / "0.safetensors")
                assert original.keys() == initial.keys()
                assert all(np.array_equal(original[k], initial[k]) for k in original)
            if name in ("plain", "mixed", "level") and study == "walk":
                initial = load_file(path / "0.safetensors")
                same = load_file(folder / "level" / "0.safetensors")
                assert all(np.array_equal(same[k], initial[k]) for k in same)
            for u in {0, 32, n, d["budget"]}:
                weights = load_file(path / f"{u}.safetensors")
                assert sum(w.nbytes for w in weights.values()) == 98864
                assert all(np.isfinite(v).all() for v in weights.values())
            with np.load(path / "episodes.npz") as f:
                rates = {k: stats(path, f[k]) for k in f.files}
                rates.setdefault("reflected", None)
                selected = f["selected"]
                fall = float(selected[:, 1].mean())
            level = rates["selected"]
            replay = None
            changed = 0
            if d["task"] == "knee":
                with np.load(root / "retention" / f"{seed}-{name}.npz") as r:
                    level = stats(path, r["level"])
                    replay = stats(path, r["knee"])
                    changed = int((r["knee"][:, 4] != selected[:, 4]).sum())
            trials.append(
                {
                    "study": study,
                    "seed": seed,
                    "arm": name,
                    "passed": first is not None,
                    "updates": n,
                    "actions": n * steps,
                    "train_s": seconds,
                    "check_s": val,
                    "prior_updates": prior_steps,
                    "prior_s": prior_time,
                    "total_updates": n + prior_steps,
                    "total_s": seconds + prior_time,
                    "total_check_s": val + prior_checks,
                    "full_s": checks[-1]["seconds"],
                    "fall_selected": fall,
                    "level_selected": level,
                    "knee_replay": replay,
                    "changed": changed,
                    **rates,
                }
            )
            curves.extend(
                {"study": study, "seed": seed, "arm": name, **c} for c in checks
            )


def avg(rows, key):
    return float(np.mean([r[key] for r in rows]))


def delta(main, base, key):
    assert [r["seed"] for r in main] == [r["seed"] for r in base]
    x = np.array([r[key] - s[key] for r, s in zip(main, base, strict=True)])
    lo, hi = np.quantile(x[PICKS].mean(axis=1), [0.025, 0.975])
    return f"{x.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"


def training(trials, root):
    out = [
        "# Walking times and held-out outcomes",
        "",
        "Each row averages six seeds. Pass means at least 231 of 256 validation trials. Hours of robot time run in parallel. One update comprises 65,536 decisions. The first passing checkpoint is tested on 512 separate starts per seed. A miss is charged the entire budget. All times are in seconds, after GPU setup. Full costs include the complete prior lesson.",
        "",
    ]
    for study, title in (
        ("walk", "Original comparison"),
        ("short", "Short lesson on new seeds"),
    ):
        for knee in (False, True):
            out += [
                f"## {title} · {'left knee disabled' if knee else 'level walking'}",
                "",
                "| Method | Passed | New updates | New actions | New s | Prior s | Total updates | Total s | Checks s¹ | Test | Fell | Healthy² |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            groups = {}
            for name, label in LABELS.items():
                a = [r for r in trials if r["study"] == study and r["arm"] == name]
                if not a or knee != (name in ("scratch", "from_level", "from_mixed")):
                    continue
                groups[name] = a
                out.append(
                    f"| {label} | {sum(r['passed'] for r in a)}/6 | {avg(a, 'updates'):.2f} | {avg(a, 'actions'):,.0f} | {avg(a, 'train_s'):.3f} | {avg(a, 'prior_s'):.3f} | {avg(a, 'total_updates'):.2f} | {avg(a, 'total_s'):.3f} | {avg(a, 'total_check_s'):.3f} | {avg(a, 'selected'):.2%} | {avg(a, 'fall_selected'):.2%} | {avg(a, 'level_selected'):.2%} |"
                )
            out += [""]
            if knee:
                ref = groups["scratch"]
                for name, rows in groups.items():
                    if name == "scratch":
                        continue
                    out.append(
                        f"**{LABELS[name]}** used {avg(ref, 'updates') - avg(rows, 'updates'):.2f} fewer knee updates. Scratch divided by transfer was {avg(ref, 'train_s') / avg(rows, 'train_s'):.2f}× for knee training and {avg(ref, 'total_s') / avg(rows, 'total_s'):.2f}× including earlier training. Paired change in total training seconds was {delta(rows, ref, 'total_s')}."
                    )
                    out.append("")
        sy = read(root / study / "system.json")
        out += [
            f"Setup took {sy['setup']:.2f} s. Running all arms through their caps took {sy['total']:.2f} s including setup, validation, held-out tests and saving files.",
            "",
        ]
    out += [
        "¹ Checks include all validation through selection plus the entire prior validation schedule, separate from training. ² Healthy is level success with every motor working at the selected checkpoint. Brackets use the 2.5th and 97.5th percentiles over all 46,656 ordered resamples of the six seed pairs. These describe variation among those seeds on one GPU.",
        "",
        "## After all scheduled updates",
        "",
        "Test at update 96 for the original walking lessons, 32 for the short lesson and 160 for knee training. Reflection is supplied with the correct side. All other tests use unchanged weights.",
        "",
        "| Study | Policy | Healthy | Slick | Uphill | Load | Left off | Right off | Right off, reflected |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for study, name in dict.fromkeys((r["study"], r["arm"]) for r in trials):
        a = [r for r in trials if r["study"] == study and r["arm"] == name]
        txt = [
            f"{avg(a, key):.2%}" if a[0][key] is not None else "—"
            for key in ("level", "slick", "hill", "load", "knee", "right", "reflected")
        ]
        out.append(f"| {study} | {LABELS[name]} | " + " | ".join(txt) + " |")
    return out


def diagnoses(root, details):
    out = [
        "",
        "## Choosing a side without retraining",
        "",
        "Each condition has 3,072 starts across six varied-practice actors after 160 knee updates. The check time is supplied. The fresh two-pulse batch includes a matched one-pulse rule. Known means the correct side was supplied. The last column is how often the rule chose the right-side reflection on actual right failures.",
        "",
        "| Experiment | Method | Healthy | Left off | Right off | Fell with right off | Reflected with right off |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "original": "Unchanged",
        "probe": "Pulse only",
        "single": "One-pulse rule",
        "infer": "Inferred side",
        "known_probe": "Pulse + known",
        "known": "Known, no pulse",
    }
    for batch in ("diagnosis", "double"):
        group = []
        for seed in range(51, 57):
            with np.load(root / batch / f"{seed}.npz") as f:
                group.append({k: f[k] for k in f.files})
        for k in group[0]:
            onset, arm = k.split("_", 1)
            tag = (
                ("Start" if onset == "0" else "Moving")
                if batch == "diagnosis"
                else "Moving, two pulses"
            )
            for seed, data in enumerate(group, 51):
                a = data[k]
                assert a.shape == (512, 3, 9) and np.isfinite(a).all()
                for i, side in enumerate(("healthy", "left", "right")):
                    rate = stats(k, a[:, i, :6])
                    details.append(
                        {
                            "batch": batch,
                            "seed": seed,
                            "step": int(onset),
                            "method": arm,
                            "side": side,
                            "success": rate,
                            "fall": float(a[:, i, 1].mean()),
                            "reflected": float(a[:, i, 8].mean()),
                        }
                    )
                if arm == "infer":
                    # Dynamics on the GPU can diverge slightly before the scheduled check.
                    diff = abs(a[:, :, 6:8] - data[onset + "_probe"][:, :, 6:8])
                    assert np.median(diff) < 0.001
                    left, right = a[:, :, 6], a[:, :, 7]
                    assert np.array_equal(
                        a[:, :, 8],
                        (right < (3 if batch == "diagnosis" else 5))
                        & (left > right + 2),
                    )
            combined = np.concatenate([elem[k] for elem in group])
            rates = combined[:, :, 4].mean(0)
            out.append(
                f"| {tag} | {labels[arm]} | {rates[0]:.2%} | {rates[1]:.2%} | {rates[2]:.2%} | {combined[:, 2, 1].mean():.2%} | {combined[:, 2, 8].mean():.2%} |"
            )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=HERE / "results")
    p.add_argument("--out", type=Path, default=HERE)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    trials, curves, details = [], [], []
    for study in ("walk", "short"):
        collect(args.root, study, trials, curves)
    text = training(trials, args.root)
    checks = read(args.root / "retention" / "check.json")
    assert sum(r["changed"] for r in trials) == checks["disagreements"]
    text += [
        "",
        f"Reloaded {checks['pairs']} knee checkpoints and replayed the same {checks['pairs'] * 512:,} starts. {checks['disagreements']} outcomes changed, at most {max(r['changed'] for r in trials)} per checkpoint. The main comparison retains the original test. The healthy test at the selected checkpoint comes from the reload. See [paired measurements](trials.csv).",
    ]
    text += diagnoses(args.root, details)
    save_csv(args.out, "trials", trials)
    save_csv(args.out, "curves", curves)
    save_csv(args.out, "diagnosis", details)
    (args.out / "REPORT.md").write_text("\n".join(text) + "\n")
    print(
        f"Verified {len(trials)} learning runs, {len(curves)} validation checks and {len(details)} diagnosis groups."
    )


if __name__ == "__main__":
    main()
