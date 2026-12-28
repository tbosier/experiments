"""Replay the two saved Astra proposals, compile, test transfer and distill the policy."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from learner import Learner
from sleep_baseline import fit_parities, infer
from sleep_compiler import arguments, build, locate_martin, parse, run_graph, run_native
from sleep_logic import accuracy, load_reader, questions
from sleep_policy import decisions, replay, tensor
from sleep_preferences import preserve
from sleep_propose import DEV_SEED, N_DEMOS, ORDER, ROOT, make_prompt, observations
from sleep_repair import calibration, changed, prompt, repaired, verify
from sleep_transfer import (
    check_memory,
    cost,
    remember,
    specialization,
    study,
    variants,
    vote,
)
from sleep_world import INPUTS, PATTERNS, generate

SAVED = ROOT / "sleep"
FRESH_SEED = 672913
CHECKS = [0, 4, 16, 64, 128, 256, 512]
PUBLIC = [f"f{i}" for i in range(4)] + [f"w{i}" for i in range(N_DEMOS)]
SWAP = np.array([0, 2, 1, 3])


def read(path):
    return json.loads(path.read_text())


def pack_labels(exports):
    # The old reader uses key 2*a+b. The compiler uses a+2*b.
    return np.stack([exports[f"f{i}"][SWAP] for i in np.argsort(ORDER)]).astype(bool)


def check_logic(labels, preferences):
    # Reward-based admission test using only the discovery cohort.
    prior = ROOT / "curricula"
    with np.load(prior / "composition/memory.npz") as z:
        counts = z["counts"][0, :64].sum(0)
    if (counts[..., 1] == 0).any() or not np.array_equal(
        labels, 2 * counts[..., 0] > counts[..., 1]
    ):
        raise ValueError("Rejected a rule contradicting observed reward majorities")
    # Reserve the confirmation cohort and evaluate without table reads by the policy.
    cfg = read(prior / "run.json")
    reader = load_reader(prior)
    n = cfg["seeds"]
    with np.load(SAVED / "logic.npz") as z:
        tests = questions(reader, int(z["seed"]) + 3)
        q = torch.from_numpy(labels.reshape(1, 16)).float().expand(n, -1)
        scores = accuracy(q, tests)[0, n // 2 :]
        with_preferences = accuracy(
            torch.from_numpy(preferences.reshape(n, 16)).float(), tests
        )[0, n // 2 :]
        np.testing.assert_array_equal(with_preferences, z["teacher"][n // 2 :])
        additional = questions(reader, 719303)
        extra = accuracy(
            torch.cat([q, torch.from_numpy(preferences.reshape(n, 16)).float()]),
            additional,
        )[:, n // 2 :]
        return {
            "score": scores,
            "preferences": with_preferences,
            "fresh": extra,
            "teacher": z["teacher"][n // 2 :],
            "prior": z["accuracy"][0, 1, n // 2 :],
            "replayed": z["accuracy"][-1, 1, n // 2 :],
            "commutes": (labels[:, 1] == labels[:, 2]),
            "labels": labels,
        }


def old_network(cfg):
    n = cfg["seeds"]
    j = cfg["replay"].index("forecast")
    return {
        k: v[j * n : (j + 1) * n].contiguous()
        for k, v in load_file(SAVED / "warehouse.safetensors").items()
    }


def distill(weights, target, admit, device, out):
    # Only the compiled policy supplies targets, including synthetic inputs.
    net = Learner({k: v.to(device) for k, v in weights.items()}, 0.012)
    x = tensor(INPUTS, device)[None].expand(len(admit), -1, -1)
    selected = {k: v.clone() for k, v in weights.items()}
    first = np.full(len(admit), -1)
    history = []
    last = 0
    for step in CHECKS:
        replay(
            net,
            x,
            target,
            np.broadcast_to(admit[:, None], target.shape).copy(),
            step - last,
        )
        last = step
        # The deployment check uses the actual CPU inference path.
        state = {k: v.cpu() for k, v in net.snapshot().items()}
        pred = decisions(state, x.cpu())
        history.append(pred)
        passed = admit & (first < 0) & (pred == target).all(1)
        first[passed] = step
        for key in state:
            selected[key][passed] = state[key][passed]
    path = out / "integrated.safetensors"
    save_file(selected, path)
    restored = load_file(path)
    actual = decisions(restored, x.cpu())
    np.testing.assert_array_equal(
        actual, np.where((first >= 0)[:, None], target, history[0])
    )
    return restored, actual, np.stack(history), first


def export_agent(out, weights, cache):
    keys = np.flatnonzero(cache[0])
    model = {k: v[0].contiguous() for k, v in weights.items()}
    model["locations"] = torch.from_numpy(keys)
    model["actions"] = torch.from_numpy(cache[0, keys])
    save_file(model, out / "warehouse_agent.safetensors")


def assess(logs, truth, result, rule, settings):
    observed = logs.visits[:3].sum(0)
    simple = vote(logs.pattern, observed) > 0
    admitted = result["admit"]
    deployed = np.where(admitted[:, None], rule, simple)
    memory = remember(logs.pattern, logs.visits[3:6], deployed, settings)
    day7 = logs.visits[6]
    row = np.arange(len(rule))[:, None]
    general = truth.ordinary | truth.warning
    new = (observed.sum(2) == 0) & (logs.visits[3].sum(2) > 0)
    disagree = (simple != rule)[row, logs.pattern]
    return (
        deployed,
        memory,
        {
            "kept": memory.sum(1),
            "local_kept": (memory & truth.local).sum(1),
            "equal_vote_on_day4": ~(new & disagree).any(1),
            "hidden_disagreements": ((simple != rule) & truth.withheld).sum(1),
            "policy_correct": (deployed == general).all(1),
            "cost_rules": cost(logs.pattern, day7, deployed),
            "cost_rules_memory": cost(logs.pattern, day7, deployed, memory),
            "cost_vote_memory": cost(
                logs.pattern,
                day7,
                simple,
                remember(logs.pattern, logs.visits[3:6], simple, settings),
            ),
            "cost_rules_basic": cost(
                logs.pattern,
                day7,
                deployed,
                remember(
                    logs.pattern,
                    logs.visits[3:6],
                    deployed,
                    {
                        "min_days": 1,
                        "min_incidents": 1,
                        "max_clear_percent": 100,
                        "rank_by": "net_cost",
                    },
                ),
            ),
        },
    )


def evaluate_old(out, cfg, logs, truth, result, settings, device):
    weights = old_network(cfg)
    row = np.arange(len(logs.pattern))[:, None]
    old_cache = np.zeros_like(logs.pattern, float)
    with np.load(SAVED / "warehouse.npz") as z:
        keys, signs = z["exceptions"][-1].transpose(2, 0, 1)
        old_cache[row, keys.astype(int)] = signs
        old = z["decisions"][-1]
        target_cost = z["cost"][-1, cfg["methods"].index("adaptive")]
    x = tensor(INPUTS, torch.device("cpu"))[None].expand(len(old), -1, -1)
    np.testing.assert_array_equal(decisions(weights, x), old)
    teacher = result["day3_prediction"]
    saved, new, hist, first = distill(weights, teacher, result["admit"], device, out)
    days = logs.visits[3:6]
    cache = remember(logs.pattern, days, new, settings)
    export_agent(out, saved, cache)
    seventh = logs.visits[6]
    day7 = cost(logs.pattern, seventh, old, old_cache)
    np.testing.assert_allclose(day7, target_cost, rtol=1e-6)
    target = truth.ordinary | truth.warning
    return {
        "first": first,
        "trace": hist,
        "checks": np.array(CHECKS),
        "target": target,
        "old": old,
        "integrated": new,
        "memory": np.stack(
            [np.flatnonzero(c)[:8].tolist() + [-1] * (8 - int(c.sum())) for c in cache]
        ),
        "withheld": truth.withheld,
        "warning": truth.warning,
        "cost_old": cost(logs.pattern, seventh, old),
        "cost_old_memory": day7,
        "cost_old_newmemory": cost(
            logs.pattern, seventh, old, remember(logs.pattern, days, old, settings)
        ),
        "cost_integrated": cost(logs.pattern, seventh, new),
        "cost_integrated_memory": cost(logs.pattern, seventh, new, cache),
    }


def compile_and_run(source, path, names, native):
    graph, audit = build(source, path, names, native)
    if native:
        return run_native(path.with_suffix(".bin"), arguments(8)), audit
    return {
        name: run_graph(graph, name, np.arange(1 << width))
        for name, (width, _) in graph["exports"].items()
    }, audit


def run(responses, out, device, martin):
    torch.set_num_threads(4)
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    first = read(responses / "astra.json")
    second = read(responses / "adapter.json")
    source = first["proposal"]["source"]
    settings = first["proposal"]["memory"]
    check_memory(settings)
    if (responses / "experience.txt").read_text() != make_prompt() or (
        responses / "calibration.txt"
    ).read_text() != prompt(source):
        raise ValueError("Proposals must correspond to the frozen synthetic inputs")
    lib = parse(source)
    if any(
        k not in lib or len(lib[k].arguments) != (2 if k.startswith("f") else 8)
        for k in PUBLIC
    ):
        raise ValueError("Unexpected public rule signature")
    base, audit = compile_and_run(source, out / "library", PUBLIC, martin)
    preferences, storage = preserve(out, ROOT / "curricula")
    logic = check_logic(pack_labels(base), preferences)
    np.savez_compressed(out / "logic.npz", **logic)
    demos = np.stack([base[f"w{i}"] for i in range(N_DEMOS)]).astype(bool)
    demo_logs, demo_truth = generate(N_DEMOS, DEV_SEED)
    demo_votes = vote(demo_logs.pattern, demo_logs.visits[:3].sum(0))
    if ((demos != (demo_votes > 0)) & (demo_votes != 0)).any():
        raise ValueError("Proposed rules contradict development votes")
    family, binding = variants(demos[0])
    if not all((family == p).all(1).any() for p in demos):
        raise ValueError("Development rules do not share a signed permutation family")
    baseline = infer(observations()["warehouses"])
    print(
        "Templates",
        len(family),
        "| simple baseline identical",
        np.array_equal(demos, baseline),
        flush=True,
    )
    combined = source + "\n" + second["proposal"]["source"]
    verified = verify(combined)
    train, valid = calibration()
    simple_adapter = fit_parities(changed(train), train)
    keys = np.arange(PATTERNS)
    cfg = read(SAVED / "warehouse.json")
    summary = {
        "first": first["invocation"],
        "second": second["invocation"],
        "program_nodes": audit["nodes"],
        "preferences": storage,
        "native": bool(martin),
        "variants": len(family),
        "demo_exact": int(
            (demos == (demo_truth.ordinary | demo_truth.warning)).all(1).sum()
        ),
        "baseline_cases_equal": int((baseline == demos).sum()),
        "adapter_correct": int((verified[changed(keys)] == keys).sum()),
        "parity_correct": int((simple_adapter[changed(keys)] == keys).sum()),
        "validation_pairs": len(valid),
        "hardware": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
        "seeds": cfg["seeds"],
    }
    choices = family.astype(np.float32)
    for cohort, seed, stream in [
        ("archive", cfg["seed"], 762),
        ("fresh", FRESH_SEED, 763),
    ]:
        logs, truth = generate(cfg["seeds"], seed)
        trial = study(logs, truth, choices, stream)
        params = binding[trial["best"]]
        bound = [specialization(f"world{i}", p) for i, p in enumerate(params)]
        # Verify the binding implementation independently by recompiling every call.
        library = parse(source + "\n" + "\n".join(bound))
        rule = np.stack([library[f"world{i}"].outputs for i in range(len(params))])
        np.testing.assert_array_equal(rule, trial["day3_prediction"])
        trial["bindings"] = params
        deployed, _, info = assess(logs, truth, trial, rule, settings)
        trial.update(info)
        if cohort == "archive":
            # A deployable native example. The board adapter is inlined and simplified.
            demo = combined + "\n" + bound[0] + "\n" + repaired("world0")
            names = ["world0", "repairedworld0"] + [f"d{i}" for i in range(8)]
            native, demo_audit = compile_and_run(demo, out / "agent0", names, martin)
            fixed = sum(native[f"d{i}"].astype(int) << i for i in range(8))
            np.testing.assert_array_equal(fixed, verified)
            np.testing.assert_array_equal(native["world0"], rule[0])
            np.testing.assert_array_equal(native["repairedworld0"], rule[0, fixed])
            summary["agent0_nodes"] = demo_audit["nodes"]
            neural = evaluate_old(out, cfg, logs, truth, trial, settings, device)
            np.savez_compressed(out / "neural.npz", **neural)
            print(
                "NN perfect by sampled checkpoint",
                np.unique(neural["first"], return_counts=True),
                flush=True,
            )
        # Reuse the tested adapter for every world, even with no lookup memory.
        repaired_input = verified[changed(keys)]
        trial["repaired_exact"] = (
            deployed[:, repaired_input] == (truth.ordinary | truth.warning)
        ).all(1)
        trial["cost_repaired"] = cost(
            changed(logs.pattern), logs.visits[6], deployed[:, verified]
        )
        np.savez_compressed(out / f"{cohort}.npz", **trial)
        print(
            cohort,
            {
                k: round(v.mean(), 4)
                for k, v in trial.items()
                if v.ndim == 1 and k not in {"budgets", "best"}
            },
            flush=True,
        )
    summary.update(
        elapsed=time.monotonic() - start,
        archive_seed=cfg["seed"],
        fresh_seed=FRESH_SEED,
    )
    (out / "run.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--responses", type=Path, default=ROOT / "compiler")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument(
        "--native", action="store_true", help="Build and check the Martin executables"
    )
    args = p.parse_args()
    run(
        args.responses,
        args.out,
        torch.device(args.device),
        locate_martin() if args.native else None,
    )
