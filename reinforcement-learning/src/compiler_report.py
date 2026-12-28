"""Build a self-contained policy explorer and a report from the archived measurements."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from sleep_world import generate

ROOT = Path(__file__).resolve().parent.parent
PREVIOUS = ROOT / "sleep"


def read(path):
    return json.loads(path.read_text())


def bits(arr):
    return ["".join(str(int(v)) for v in row) for row in arr]


def explorer(out, cfg, archive, neural):
    n = cfg["seeds"]
    run = read(PREVIOUS / "warehouse.json")
    j = run["replay"].index("forecast")
    old = {
        k: v[j * n : (j + 1) * n]
        for k, v in load_file(str(PREVIOUS / "warehouse.safetensors")).items()
    }
    new = load_file(str(out / "integrated.safetensors"))
    rows = np.stack(
        [
            np.concatenate(
                [m[k].reshape(n, -1) for k in ("w0", "b0", "w1", "b1", "w2", "b2")],
                axis=1,
            )
            for m in (old, new)
        ]
    )
    logs, _ = generate(n, cfg["archive_seed"])
    locations = [
        [[int(key), int(logs.pattern[i, key])] for key in ids if key >= 0]
        for i, ids in enumerate(neural["memory"])
    ]
    data = {
        "accepted": np.load(out / "deployment.npz")["accepted"].tolist(),
        "weights": base64.b64encode(rows.astype("<f4").tobytes()).decode(),
        "worlds": n,
        "stride": rows.shape[2],
        "steps": neural["first"].tolist(),
        "bindings": archive["bindings"].tolist(),
        "locations": locations,
        "target": bits(neural["target"]),
        "hidden": bits(neural["withheld"]),
        "library": read(out / "library.graph.json"),
        "decoder": read(out / "agent0.graph.json"),
        "source": (out / "library.rules").read_text().split("w1(")[0].strip(),
    }
    template = (ROOT / "src/sleep_explorer.html").read_text()
    content = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    (out / "explorer.html").write_text(template.replace("__MEASUREMENTS__", content))


def interval(x):
    rng = np.random.default_rng(84701)
    ids = rng.integers(0, len(x), size=(10000, len(x)))
    low, high = np.quantile(x[ids].mean(1), [0.025, 0.975])
    return f"{x.mean():+.2f} [{low:+.2f}, {high:+.2f}]"


def protection(out):
    original = dict(np.load(out / "deployment.npz"))
    other = dict(np.load(out / "replication/deployment.npz"))
    rows = [
        "## Should the update replace the old network?",
        "",
        f"The archived agents avoided {original['old_extra'].sum() - original['integrated_extra'].sum()} unnecessary pauses after integration but missed {original['integrated_local_misses'].sum() - original['old_local_misses'].sum()} additional persistent local incidents. The earlier network had learned a few broad pauses that happened to protect specific sites.",
        "",
        "After observing this tradeoff I added an optional cost check. Both policies get the same eight-slot allowance and the same exception selector. The check accepts a candidate only if replaying days four through six costs no more than replaying them with its predecessor. The replication uses 128 additional agents trained in new worlds after the check was specified. All comparisons below use day seven except the separate warning probe.",
        "",
        "| Cohort | Policy | Mean cost | Correct on held-out warning | Lower cost than unconditional integration, paired 95% interval |",
        "|---|---|---:|---:|---:|",
    ]
    for cohort, measures in (("Archive", original), ("Replication", other)):
        for key, name in (
            ("old", "Before"),
            ("integrated", "Always update"),
            ("protected", "Check recent cost"),
        ):
            delta = (
                interval(measures["integrated"] - measures[key])
                if key != "integrated"
                else "—"
            )
            rows.append(
                f"| {cohort} | {name} | {measures[key].mean():.2f} | {measures[key + '_warning'].sum()}/{len(measures[key])} | {delta} |"
            )
    return [
        *rows,
        "",
        f"The check kept the updated policy for {original['accepted'].sum()} archived agents and {other['accepted'].sum()} replication agents, including cases where no weights needed to change. In replication the cost difference from leaving all agents alone was only {other['old'].mean() - other['protected'].mean():.2f} units per 1,000. The largest gain was in coverage of withheld warnings.",
        "",
    ]


def report(out):
    cfg = read(out / "run.json")
    a, b, n, l = [
        dict(np.load(out / (key + ".npz")))
        for key in ["archive", "fresh", "neural", "logic"]
    ]
    explorer(out, cfg, a, n)
    k = cfg["seeds"]
    total = k * 2
    lines = [
        "# What survived compilation?",
        "",
        "[Interactive policy explorer](explorer.html) · [Experiment design](DESIGN.md) · [Run configuration](run.json)",
        "",
        "## Recovering a rule with few observations",
        "",
        "Each entry counts worlds where all 256 general decisions were correct. A unique fit has one highest-scoring behavior among the signed sensor permutations. Ties in the first two columns use the first candidate. These are measurements before the day-four check.",
        "",
        "| Visits | Previous worlds | Fresh worlds | Unique and correct across both | General accuracy | Exact-pattern vote accuracy |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for budget, x, y in zip(a["budgets"], a["curve"], b["curve"], strict=True):
        both = np.concatenate([x, y])
        lines.append(
            f"| {budget} | {int(x[:, 0].sum())}/{k} | {int(y[:, 0].sum())}/{k} | {int(both[:, 2].sum())}/{total} | {both[:, 5].mean():.2%} | {both[:, 4].mean():.2%} |"
        )
    lines += [
        "",
        f"The non-LLM search matched Astra on {cfg['baseline_cases_equal']}/768 development decisions including unobserved cases. With identical starting functions and a deterministic search, the first warehouse template gives identical transfer. The search considered {cfg['variants']:,} distinct mappings per world. We supplied the family of allowed sensor changes.",
        "",
        "## When the sensor board changes",
        "",
        "| Measurement | Previous worlds | Fresh worlds |",
        "|---|---:|---:|",
    ]
    for name, key in [
        ("Original boards passing validation", "admit"),
        (
            "Validation with identical candidate and majority choices",
            "equal_vote_on_day4",
        ),
        ("Original boards with correct general policy", "policy_correct"),
        ("Changed boards with a unique best permutation", "shift_unique"),
        ("Changed boards correct before repair", "shift_correct"),
        ("Changed boards accepted before repair", "shift_admit"),
        ("Changed boards correct after repair", "repaired_exact"),
    ]:
        lines.append(f"| {name} | {a[key].sum()}/{k} | {b[key].sum()}/{k} |")
    lines += [
        "",
        f"On original boards, the two methods disagreed on {a['hidden_disagreements'].mean():.0f} withheld patterns per archived world. Those patterns never occur in the day-four checks. Ties pass the validation rule. The exhaustive simulator probe supplies the evidence for behavior on unseen inputs.",
        "",
        f"The new board experiment gave Astra 16 calibration pairs and checked {cfg['validation_pairs']} other observed pairs before acceptance. The adapter reconstructed {cfg['adapter_correct']}/256 old readings. A parity search using the same pairs recovered {cfg['parity_correct']}/256. Both counts include the 16 examples.",
        "",
        "## Integrating the rule into the saved networks",
        "",
        "| Checkpoint | Networks correct everywhere | Withheld warning handled | All held-out patterns correct, fraction |",
        "|---:|---:|---:|---:|",
    ]
    warn = n["warning"] & n["withheld"]
    for step, prediction in zip(n["checks"], n["trace"], strict=True):
        good = prediction == n["target"]
        lines.append(
            f"| {step} updates | {good.all(1).sum()}/{k} | {good[warn].sum()}/{k} | {good[n['withheld']].mean():.2%} |"
        )
    lines += [
        "",
        f"The saved checkpoint is the first tested one matching the compiled decision on every input. The model falls back to its original weights on a rejected or incomplete update. {int((n['first'] < 0).sum())} agents needed fallback.",
        "",
        "## Day-seven cost with noisy and location-specific incidents",
        "",
        "Lower cost per 1,000 visits is better. These visits exclude all deliberately withheld patterns. A perfect general policy can still miss random incidents and site-specific events. The eight-slot strategies use different histories as detailed in the design.",
        "",
        "| Policy | Previous worlds | Fresh worlds |",
        "|---|---:|---:|",
    ]
    for label, key in [
        ("Changed board, accept best permutation unconditionally", "shift_cost"),
        ("Changed board, apply validation fallback", "shift_guarded"),
        ("Changed board, repair with XOR", "cost_repaired"),
        ("Compiled policy, no exceptions", "cost_rules"),
        ("Compiled policy + proposed exceptions", "cost_rules_memory"),
        ("Majority + proposed exceptions", "cost_vote_memory"),
        ("Compiled policy + highest net costs", "cost_rules_basic"),
    ]:
        lines.append(f"| {label} | {a[key].mean():.2f} | {b[key].mean():.2f} |")
    for label, key in [
        ("Prior network, no exceptions", "cost_old"),
        ("Prior network + original memory", "cost_old_memory"),
        ("Prior network + proposed exceptions", "cost_old_newmemory"),
        ("Updated network, no exceptions", "cost_integrated"),
        ("Updated network + proposed exceptions", "cost_integrated_memory"),
    ]:
        lines.append(f"| {label} | {n[key].mean():.2f} | — |")
    lines += [
        "",
        f"With the same proposed exception policy, the cost saved by updating the network was **{interval(n['cost_old_newmemory'] - n['cost_integrated_memory'])}**. Positive values favor the update. The interval uses 10,000 paired bootstrap draws over archived worlds. It conditions on the two saved proposals.",
        "",
        f"The eight-slot policy retained {a['kept'].mean():.2f} records per archived agent and {b['kept'].mean():.2f} per fresh world. Of {int(a['kept'].sum() + b['kept'].sum())} retained records, {int(a['local_kept'].sum() + b['local_kept'].sum())} corresponded to permanent local exceptions.",
        "",
        *protection(out),
        "## Four-choice logic and ties",
        "",
        "| Method | Original confirmation questions | Fresh draw from same split |",
        "|---|---:|---:|",
        f"| Before the earlier sleep study | {l['prior'].mean():.3%} | — |",
        f"| Earlier neural replay | {l['replayed'].mean():.3%} | — |",
        f"| Boolean output alone | {l['score'].mean():.3%} | {l['fresh'][0].mean():.3%} |",
        f"| Boolean output + within-class order | {l['preferences'].mean():.3%} | {l['fresh'][1].mean():.3%} |",
        f"| Original reward estimates | {l['teacher'].mean():.3%} | {l['fresh'][1].mean():.3%} |",
        "",
        f"Each draw has 65,536 questions across 64 agents. The compact preferences preserve all {cfg['preferences']['menus_checked']:,} possible ordered menus of predicted bit pairs over the 128 agents and four operations, so the original estimates and the compact version agree on any draw with the same reader. The {cfg['preferences']['bytes_per_agent']} bytes per agent replace {cfg['preferences']['source_bytes_per_agent']} bytes of counters for greedy selection only. This excludes the shared program and frozen reader, and loses the ability to update the old empirical means.",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    report(p.parse_args().out)
