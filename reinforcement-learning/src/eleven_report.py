"""Rebuild town eleven tables from the checkpoint indexes. Uses no models."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

METHODS = {
    "scratch": "Scratch on 11",
    "tune": "Fine-tune",
    "tune16": "Fine-tune + 16",
    "local": "Frozen + cues",
    "cue16": "Absorb cues, 16",
    "cue64": "Absorb cues, 64",
    "cue128": "Absorb cues, 128",
    "cue256": "Absorb cues, 256",
}
FOLDERS = ("bases", "wake", *tuple(METHODS)[2:])


def csv_out(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(records[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)


def trials(index):
    """Join each deployed policy to the exact old model and training run that produced it."""
    rows = []
    for ident, day in sorted(index["wake"].items()):
        seed, width = day["seed"], day["width"]
        base = index["bases"][f"{width}-{seed}"]
        assert day["base"]["old"] == base["test"]
        for method in METHODS:
            local = method.startswith("cue") or method == "local"
            name = "scratch" if method == "scratch" else "tune"
            stage = "wake" if method in ("scratch", "tune") else method
            source = index["local"][ident] if local else day
            practice = source if local else day[name]
            saved = index[stage][ident]
            assert saved["base_sha256"] == source["base_sha256"] == base["sha256"]
            target = day["target"]
            hits = [x[2] >= target for x in practice["curve"]]
            assert len(hits) == practice["updates"] and not any(hits[:-1])
            assert hits[-1] == practice["passed"]
            assert hits[-1] or practice["updates"] == day["cap"]
            assert practice["actions"] == practice["updates"] * day["lanes"] * 10
            offline = saved.get("steps", 0)
            if offline:
                assert saved["wake_sha256"] == source["sha256"]
                assert saved["old_mass"] == 0.5 and method.endswith(str(offline))
            result = saved["score"] if stage != "wake" else practice["score"]
            assert len(result["old"]) == 10
            assert all(0 <= v <= 1 for v in [*result["old"], result["new"]])
            if method == "local":
                assert result["old"] == base["test"]
            prior_s = 0 if method == "scratch" else base["training_s"]
            prior_actions = 0 if method == "scratch" else base["actions"]
            sleep_s = saved.get("sleep_s", 0)
            note_s = source["teacher_s"] if offline else 0
            cost = practice["training_s"] + note_s + sleep_s
            rows.append(
                {
                    "seed": seed,
                    "width": width,
                    "variant": day["variant"],
                    "method": method,
                    "weight_bytes": saved["weight_bytes"],
                    "trainable_while_awake": (
                        source["patch_bytes"] if local else base["weight_bytes"]
                    )
                    // 4,
                    "base_actions": prior_actions,
                    "base_training_s": prior_s,
                    "start_new": day["scratch_start"]
                    if method == "scratch"
                    else day["base"]["new"],
                    "ppo_updates": practice["updates"],
                    "actions": practice["actions"],
                    "validation_actions": practice["validation_actions"],
                    "qualified_before_sleep": int(practice["passed"]),
                    "sleep_steps": offline,
                    "ppo_s": practice["training_s"],
                    "validation_s": practice["validation_s"],
                    "new_teacher_s": note_s,
                    "sleep_s": sleep_s,
                    "incremental_s": cost,
                    "with_checks_s": cost + practice["validation_s"],
                    "lifetime_train_s": prior_s
                    + cost
                    + (base["teacher_s"] if offline else 0),
                    "lifetime_actions": prior_actions + practice["actions"],
                    "old_before": mean(base["test"]),
                    "old_after": mean(result["old"]),
                    "new_after": result["new"],
                    "permit": result["permit"],
                    "ferry": result["ferry"],
                    "passed_new": int(result["new"] >= target),
                    "passed_all": int(min(result["new"], *result["old"]) >= target),
                    "file": stage + "/" + saved["file"],
                    **{f"old_{i + 1}": v for i, v in enumerate(result["old"])},
                }
            )
    return rows


def timing_delta(a, b):
    assert [z["seed"] for z in a] == [z["seed"] for z in b]
    times = np.array(
        [[x["incremental_s"], y["incremental_s"]] for x, y in zip(a, b, strict=True)]
    )
    indices = np.random.default_rng(78193).integers(len(a), size=(10000, len(a)))
    draws = times[indices].mean(1)
    lo, hi = np.quantile(draws[:, 0] / draws[:, 1], [0.025, 0.975])
    return f"{times[:, 0].mean() / times[:, 1].mean():.2f}× [{lo:.2f}, {hi:.2f}]"


def report(folder):
    index = {
        name: json.loads((folder / name / "index.json").read_text()) for name in FOLDERS
    }
    rows = trials(index)
    csv_out(folder / "scores.csv", rows)
    files = [
        {
            "stage": stage,
            "file": r["file"],
            "width": r["width"],
            "seed": r["seed"],
            "variant": r.get("variant", ""),
            "file_bytes": r["file_bytes"],
            "teacher_bytes": r["teacher_bytes"],
            "sha256": r["sha256"],
            "parent_base": r.get("base_sha256", ""),
            "parent_wake": r.get("wake_sha256", ""),
        }
        for stage, group in index.items()
        for _, r in sorted(group.items())
    ]
    csv_out(folder / "checkpoints.csv", files)
    data = list(index["bases"].values())
    widths = sorted({d["width"] for d in data})
    total = sum(f["file_bytes"] for f in files)
    lines = [
        "# Learning town eleven without revisiting towns one through ten",
        "",
        "[Interpretation and reproduction](README.md) · [All scores and timings](scores.csv) · [Checkpoint inventory](checkpoints.csv)",
        "",
        "## What was already paid for?",
        "",
        "Each starting network learned all ten towns together over 27 PPO updates and 19,200 actions. One independently trained actor per seed. The old score uses exactly the same trips as the retention test. File size includes a 7,856-byte rehearsal table and the safetensors header.",
        "",
        "| Hidden width | Seeds | Policy bytes | File bytes | Old success | Train ms | Load and check file ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for w in widths:
        start = [d for d in data if d["width"] == w]
        load = mean(z["base_load_s"] for z in index["wake"].values() if z["width"] == w)
        lines.append(
            f"| {w} | {len(start)} | {start[0]['weight_bytes']:,} | {start[0]['file_bytes']:,} | {mean(mean(z['test']) for z in start):.2%} | {mean(z['training_s'] for z in start) * 1000:.2f} | {load * 1000:.2f} |"
        )
    lines.extend(
        [
            "",
            f"The archive lists {len(files):,} checkpoint files totaling {total:,} bytes across all sizes, seeds, variants and stages. This includes saved training notes, model copies and headers. Each row below reports only the learned values used by one deployed policy.",
            "",
            "## Reading the comparisons",
            "",
            "Each PPO update uses 96 trips, 960 actions and three optimizer steps. Stop when 256 validation trips in town eleven reach 80%, after at least one update. Charge failures at the 32-update limit. Each test uses 512 separate trips per town. Test results never select a checkpoint.",
            "",
            "Train time includes PPO and any new teacher construction and replay. Checks are separate. Times exclude loading, generating common draws, final testing and saving. Old is mean success over the original ten towns. New is town eleven. Pass 11 counts seeds reaching 80% on the new test. Pass all requires 80% in each of the eleven towns simultaneously.",
            "",
            "Scratch uses only the new town. Its old score measures incidental transfer. Keeping the old actor separately would double policy storage and require a selection rule. The frozen method adds ten FP32 entries to the old network. Absorbing those entries leaves one network with no lookup.",
        ]
    )
    for variant, title in (
        ("standard", "New ferry, familiar challenges"),
        ("reversed", "New ferry and a reversed permit"),
    ):
        for width in widths:
            group = [z for z in rows if z["width"] == width and z["variant"] == variant]
            arms = {m: [z for z in group if z["method"] == m] for m in METHODS}
            count = len(arms["scratch"])
            before = mean(z["start_new"] for z in arms["tune"])
            lines.extend(
                [
                    "",
                    f"## {title}, width {width}",
                    "",
                    f"Before practice the saved network scored {before:.2%} in town eleven. Averages over {count} paired seeds.",
                    "",
                    "| Method | Policy B | PPO updates | Actions | Offline steps | Train ms | Check ms | New | Old | Pass 11 | Pass all |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for method, arm in arms.items():
                assert len(arm) == count
                x = {
                    k: mean(z[k] for z in arm)
                    for k in (
                        "ppo_updates",
                        "actions",
                        "incremental_s",
                        "validation_s",
                        "new_after",
                        "old_after",
                    )
                }
                lines.append(
                    f"| {METHODS[method]} | {arm[0]['weight_bytes']:,} | {x['ppo_updates']:.2f} | {x['actions']:,.0f} | {arm[0]['sleep_steps']} | {x['incremental_s'] * 1000:.2f} | {x['validation_s'] * 1000:.2f} | {x['new_after']:.2%} | {x['old_after']:.2%} | {sum(z['passed_new'] for z in arm)}/{count} | {sum(z['passed_all'] for z in arm)}/{count} |"
                )
            if all(z["qualified_before_sleep"] for z in arms["tune"] + arms["scratch"]):
                lines.extend(
                    [
                        "",
                        f"Scratch time divided by fine-tuning time was {timing_delta(arms['scratch'], arms['tune'])}. The 95% interval resamples paired seeds 10,000 times.",
                    ]
                )
            else:
                n = sum(1 - z["qualified_before_sleep"] for z in arms["tune"])
                lines.extend(
                    [
                        "",
                        f"Fine-tuning missed the validation target in {n} of {count} runs. A capped time includes failed attempts.",
                    ]
                )
    (folder / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
