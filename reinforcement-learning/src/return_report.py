"""Rebuild the return-to-LunarLander report without a simulator or a GPU."""

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
from statistics import mean

import numpy as np

FIRST = ("scratch", "steering", "throttle", "skills")
BACK = ("external", "new_only", "replay")
SLEEP = ("notes", "teacher", "repair")
LABEL = {
    "scratch": "Scratch PPO",
    "steering": "Steering only",
    "throttle": "Throttle only",
    "skills": "Both lessons",
    "external": "Separate pilots",
    "new_only": "Flight only",
    "replay": "Rehearsed both",
    "notes": "Fixed notes",
    "teacher": "Saved teacher",
    "repair": "Rehearse again",
}
PREP = {"scratch": 0, "steering": 49152, "throttle": 49152, "skills": 98304}


def read(path):
    return json.loads(path.read_text())


def export(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def archive(folder):
    rows = []
    for f in sorted(folder.glob("**/*.safetensors")):
        raw = f.read_bytes()
        size = int.from_bytes(raw[:8], "little")
        header = json.loads(raw[8 : 8 + size])
        spans = sorted(
            v["data_offsets"] for k, v in header.items() if k != "__metadata__"
        )
        assert spans[0][0] == 0 and spans[-1][1] + size + 8 == len(raw)
        assert all(a[1] == b[0] for a, b in itertools.pairwise(spans))
        rows.append(
            {
                "path": f.relative_to(folder).as_posix(),
                "tensor_bytes": spans[-1][1],
                "file_bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    export(folder / "checkpoints.csv", rows)
    return {r["path"]: r for r in rows}


def scores(folder):
    cfg = read(folder / "config.json")
    files = archive(folder)
    with np.load(folder / "flights.npz") as f:
        seeds = f["seeds"].tolist()
        flights = dict(
            zip(f["names"], (f["scores"] == 12).mean(1).tolist(), strict=True)
        )
    with np.load(folder / "drills.npz") as f:
        lessons = {
            k: dict(zip(f["names"], f[k].astype(float).mean(1).tolist(), strict=True))
            for k in ("throttle", "steering")
        }
    rows = []
    for seed in seeds:
        for mode in (*FIRST, *BACK, *SLEEP):
            prefix = f"{mode}-{seed}"
            rec = read(folder / prefix / "result.json")
            assert rec["seed"] == seed and rec["method"] == mode
            curve = rec["curve"]
            if mode in SLEEP:
                stages = [(f"sleep-{q['steps']}", q) for q in curve]
            else:
                assert [q["actions"] for q in curve] == list(
                    range(0, curve[-1]["actions"] + 1, cfg["stride"])
                )
                passed = next((q["actions"] for q in curve if q["pass"]), None)
                assert passed == rec["selected"]
                end = rec["limit"] if passed is None else passed
                stages = [("before", curve[0]), ("stop", curve[end // cfg["stride"]])]
                if mode in BACK:
                    stages.append(("practice", curve[1]))
            for q in curve:
                path = prefix + "/" + q["file"]
                assert (
                    files[path]["tensor_bytes"] == q["weight_bytes"]
                    and files[path]["file_bytes"] == q["file_bytes"]
                )
                good = (
                    mean(v[0] for v in q["val"]) >= cfg["target"]
                    and q["confirm"] is not None
                    and mean(v[0] for v in q["confirm"]) >= cfg["target"]
                )
                assert good == q["pass"]
            for stage, q in stages:
                path = prefix + "/" + q["file"]
                test = np.array(q["test"])
                assert test.shape == (len(cfg["test"]), 3) and np.isfinite(test).all()
                track = prefix + "/flight.safetensors" if mode == "external" else path
                if mode not in FIRST:
                    assert track in flights
                else:
                    assert path in lessons["steering"]
                steps = q.get("actions", 0)
                active = q["weight_bytes"] + (
                    files[track]["tensor_bytes"] if mode == "external" else 0
                )
                prep = PREP.get(mode, 0)
                at = curve.index(q)
                checks = sum(
                    v[1]
                    for point in (curve[: at + 1] if mode not in SLEEP else [q])
                    for v in point["val"] + (point["confirm"] or [])
                )
                rows.append(
                    {
                        "seed": seed,
                        "method": mode,
                        "stage": stage,
                        "file": path,
                        "deployed_bytes": active,
                        "lesson_actions": prep,
                        "new_actions": steps,
                        "new_ppo_updates": steps // cfg["batch"],
                        "new_optimizer_steps": steps
                        // cfg["minibatch"]
                        * cfg["epochs"],
                        "offline_steps": q.get("steps", 0),
                        "ppo_s": q.get("train_s", 0),
                        "rollout_s": q.get("rollout_s", 0),
                        "setup_s": rec.get("setup_s", 0),
                        "validation_s": q.get("check_s", ""),
                        "validation_actions": int(checks),
                        "notes_s": rec.get("notes_s", 0),
                        "sleep_s": q.get("sleep_s", 0),
                        "passed": int(q["pass"]),
                        "test_return": float(test[:, 0].mean()),
                        "test_land": float(test[:, 2].mean()),
                        "test_actions": int(test[:, 1].sum()),
                        "test_flight": flights.get(track, ""),
                        "steering_score": lessons["steering"].get(path, ""),
                        "throttle_score": lessons["throttle"].get(path, ""),
                    }
                )
    export(folder / "scores.csv", rows)
    return cfg, seeds, rows


def summary(rows, mode, stage):
    block = [z for z in rows if z["method"] == mode and z["stage"] == stage]
    return {
        k: mean(z[k] for z in block)
        for k, v in block[0].items()
        if not isinstance(v, str)
    }


def chart(folder, rows):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 630" role="img" aria-labelledby="title">',
        '<title id="title">Initial training costs and returning pilot test results</title>',
        '<rect width="920" height="630" rx="16" fill="#f6f8fa"/>',
        '<g font-family="system-ui, sans-serif" fill="#162f46">',
    ]

    def label(x, y, t, size=15, bold=450, color="#162f46", anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" fill="{color}" text-anchor="{anchor}">{t}</text>'
        )

    def rect(x, y, w, h, c):
        svg.append(
            f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="2" fill="{c}"/>'
        )

    blue, teal, ochre, gray = "#325790", "#007367", "#ca8432", "#526a7e"
    label(35, 44, "How many actions did the first landing policy need?", 23, 650)
    for x, c, t in ((36, ochre, "Preparation"), (188, blue, "LunarLander PPO")):
        rect(x, 65, 14, 14, c)
        label(x + 22, 78, t, 14, 500, gray)
    label(886, 78, "Both stages", 14, 500, gray, "end")
    starts = [summary(rows, m, "stop") for m in FIRST]
    factor = 550 / max(z["lesson_actions"] + z["new_actions"] for z in starts)
    for i, (m, z) in enumerate(zip(FIRST, starts, strict=True)):
        y = 102 + i * 42
        label(35, y + 17, LABEL[m], 15, 550)
        pre, add = z["lesson_actions"], z["new_actions"]
        rect(196, y, pre * factor, 23, ochre)
        rect(196 + pre * factor, y, add * factor, 23, blue)
        label(886, y + 18, f"{pre + add:,.0f}", 16, 620, anchor="end")
    label(
        35,
        288,
        "Mean training actions through confirmation. Missed targets count at the limit.",
        14,
        450,
        gray,
    )
    rect(35, 311, 850, 1, "#ccd6dd")
    label(35, 351, "What survived another round of landing practice?", 23, 650)
    label(
        35,
        378,
        "One shared pilot, before and after 32,768 additional landing actions",
        15,
        430,
        gray,
    )
    for x, c, t in (
        (36, blue, "Successful landings"),
        (265, teal, "Completed flight courses"),
    ):
        rect(x, 399, 14, 14, c)
        label(x + 22, 412, t, 14, 500, gray)
    for i, (m, s, t) in enumerate(
        (
            ("replay", "before", "Before practice"),
            ("replay", "practice", "After practice"),
            ("repair", "sleep-3072", "After replay"),
        )
    ):
        z = summary(rows, m, s)
        y = 435 + i * 59
        label(35, y + 26, t, 15, 550)
        for j, (k, c) in enumerate((("test_land", blue), ("test_flight", teal))):
            w = z[k] * 594
            rect(196, y + 20 * j, w, 16, c)
            label(205 + w, y + 13 + 20 * j, f"{z[k]:.1%}", 14, 600, c)
    svg.append("</g></svg>")
    (folder / "comparison.svg").write_text("\n".join(svg) + "\n")


def report(folder):
    cfg, seeds, rows = scores(folder)
    n = len(seeds)
    chart(folder, rows)
    lines = [
        "# First lessons, forgetting and the return to LunarLander",
        "",
        "[Design and interpretation](README.md) · [Per-seed measurements](scores.csv) · [Saved tensors](checkpoints.csv)",
        "",
        "![Initial training costs and retention of both tasks](comparison.svg)",
        "",
        f"Each row averages {n} paired seeds. Each check uses two separate sets of {len(cfg['validation'])} greedy starts. A policy passes if both mean returns reach {cfg['target']} at one checkpoint. We skip the second set if the first fails. The test set of {len(cfg['test'])} fresh starts never picks a checkpoint. Landing means the simulator gave its positive terminal outcome.",
        "",
        "## First encounter",
        "",
        f"New actions are LunarLander actions until the first pass, capped at {cfg['limit']:,}. All actions include the lessons. PPO s measures new training, including physics. Checks s adds the time spent evaluating the stopping criterion only. Initial and final rates come from the test set.",
        "",
        "| Start | Passes | Lessons | New actions | All actions | New PPO updates | PPO s | Checks s | Initial landing | Final landing | Final return |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def hits(z):
        return f"{round(z['passed'] * n)}/{n}"

    for m in FIRST:
        a = summary(rows, m, "before")
        z = summary(rows, m, "stop")
        lines.append(
            f"| {LABEL[m]} | {hits(z)} | {PREP[m]:,} | {z['new_actions']:,.0f} | {PREP[m] + z['new_actions']:,.0f} | {z['new_ppo_updates']:.2f} | {z['ppo_s']:.2f} | {z['validation_s']:.2f} | {a['test_land']:.2%} | {z['test_land']:.2%} | {z['test_return']:.1f} |"
        )
    lines.extend(
        [
            "",
            "### Actions on individual seeds",
            "",
            "Each number counts additional LunarLander actions. An asterisk indicates a miss at the cap.",
            "",
            "| Seed | Scratch | Steering | Throttle | Both | Flight only | Rehearsed both | Separate pilots |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    stop = {(z["seed"], z["method"]): z for z in rows if z["stage"] == "stop"}
    for s in seeds:
        cells = []
        for m in (*FIRST, "new_only", "replay", "external"):
            z = stop[s, m]
            cells.append(f"{z['new_actions']:,}" + ("" if z["passed"] else "∗"))
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "### What did pretraining save?",
            "",
            "Each comparison subtracts the prepared arm from scratch. Positive means a saving. Intervals resample paired seeds 10,000 times. Misses count at the limit. The added lesson actions are included in the middle column. Saved seconds cover the new PPO work only.",
            "",
            "| Start | New actions saved | All actions saved, 95% interval | New PPO seconds saved, 95% interval |",
            "|---|---:|---:|---:|",
        ]
    )
    idx = np.random.default_rng(228123).integers(n, size=(10000, n))
    for method in FIRST[1:]:
        du = np.array(
            [
                stop[s, "scratch"]["new_actions"] - stop[s, method]["new_actions"]
                for s in seeds
            ]
        )
        dt = np.array(
            [stop[s, "scratch"]["ppo_s"] - stop[s, method]["ppo_s"] for s in seeds]
        )
        all_actions = du - PREP[method]
        a, b = np.quantile(all_actions[idx].mean(1), [0.025, 0.975])
        c, d = np.quantile(dt[idx].mean(1), [0.025, 0.975])
        lines.append(
            f"| {LABEL[method]} | {du.mean():+,.0f} | {all_actions.mean():+,.0f} [{a:+,.0f}, {b:+,.0f}] | {dt.mean():+.2f} [{c:+.2f}, {d:+.2f}] |"
        )
    lines.extend(
        [
            "",
            "### Retention of the original controls",
            "",
            "We tested each policy on 1,024 previously unused starts per isolated drill with its original input mask, permitted actions and reward. Higher is better within a drill. These scores are returns in different units. A decrease can reflect adaptation to the coupled physics of the full game.",
            "",
            "| Start | Steering before | Steering after | Throttle before | Throttle after |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for m in FIRST:
        a = summary(rows, m, "before")
        z = summary(rows, m, "stop")
        lines.append(
            f"| {LABEL[m]} | {a['steering_score']:.3f} | {z['steering_score']:.3f} | {a['throttle_score']:.3f} | {z['throttle_score']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Returning after the second task",
            "",
            "Here each pilot has already learned LunarLander and then encountered Drift Relay. The separate option keeps a dedicated lander and a tiny independent flight model. Flight only and Rehearsed both share a network between tasks. We charge zero new training if the saved policy passes immediately. A capped failure is an incomplete recovery.",
            "",
            "| Start | Weight bytes | Passes | Passed at zero | New actions | New PPO updates | PPO s | Checks s | Landing before | Landing at stop | Flight at stop |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for m in BACK:
        a = summary(rows, m, "before")
        z = summary(rows, m, "stop")
        lines.append(
            f"| {LABEL[m]} | {z['deployed_bytes']:,} | {hits(z)} | {hits(a)} | {z['new_actions']:,.0f} | {z['new_ppo_updates']:.2f} | {z['ppo_s']:.2f} | {z['validation_s']:.2f} | {a['test_land']:.2%} | {z['test_land']:.2%} | {z['test_flight']:.2%} |"
        )
    lines.extend(
        [
            "",
            "### Forced practice",
            "",
            "Even an immediately successful pilot received eight PPO updates on 32,768 actions as a separate test. This cost is excluded from time to first pass. Flight completion requires all 12 beacons on 512 held-out tight courses.",
            "",
            "| Start | Landing before | Landing after | Flight before | Flight after | Extra PPO s |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for m in BACK:
        a = summary(rows, m, "before")
        z = summary(rows, m, "practice")
        lines.append(
            f"| {LABEL[m]} | {a['test_land']:.2%} | {z['test_land']:.2%} | {a['test_flight']:.2%} | {z['test_flight']:.2%} | {z['ppo_s']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Can sleep recover a lost skill without another game?",
            "",
            "Fixed notes and Saved teacher each start from the same flight-only weights at zero return practice. The former uses 256 fixed FP16 examples, the latter can query the original lander on new synthetic states. Rehearse again starts from the joint pilot after eight forced updates and attempts to recover flight. All three end with one 20,500-byte actor.",
            "",
            "| Replay source | Offline updates | Training s | Passes | Test return | Landing | Flight |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for m in SLEEP:
        for k in (512, 3072):
            z = summary(rows, m, f"sleep-{k}")
            lines.append(
                f"| {LABEL[m]} | {k:,} | {z['sleep_s']:.3f} | {hits(z)} | {z['test_return']:.1f} | {z['test_land']:.2%} | {z['test_flight']:.2%} |"
            )
    setup = read(folder / "offline.json")["setup_s"]
    lines.extend(
        [
            "",
            f"The offline learner took {setup:.3f} s to initialize once. The fixed notes took an additional {summary(rows, 'notes', 'sleep-512')['notes_s'] * 1000:.2f} ms on average to create. The 512-step point includes upfront synthetic data generation for the full 3,072 steps. Replay has no new simulator actions for training. Checks and tests still use simulator episodes.",
        ]
    )
    (folder / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    report(p.parse_args().folder)
