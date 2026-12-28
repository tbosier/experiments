"""Offline policy consolidation with a learned value for transfer and exact recall."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from learner import Learner, evaluate, sync
from sleep_world import (
    CAPACITY,
    COST,
    DAYS,
    INPUTS,
    PATTERNS,
    development_examples,
    generate,
    summarize,
    utility,
)

REPLAY = ("uniform", "cost", "vote", "forecast")
# Each combination evaluates the same trajectories and the same neural update.
METHODS = {
    "before": ("fixed", "off"),
    "cache_only": ("fixed", "forecast"),
    "uniform": ("uniform", "off"),
    "popular": ("uniform", "frequency"),
    "surprise": ("uniform", "surprise"),
    "uniform_cost": ("uniform", "cost"),
    "cost": ("cost", "cost"),
    "vote": ("vote", "cost"),
    "forecast_only": ("forecast", "off"),
    "forecast_frequency": ("forecast", "frequency"),
    "forecast_cost": ("forecast", "cost"),
    "adaptive": ("forecast", "forecast"),
    "all_sites": ("fixed", "all"),
    "forecast_all": ("forecast", "all"),
}


def tensor(a, device):
    return torch.as_tensor(a, device=device, dtype=torch.float32)


def fit_manager(x, y, device, seed, updates):
    # Forecast signed cost differences from observable aggregate statistics.
    torch.manual_seed(seed)
    random = torch.Generator(device=device).manual_seed(seed)
    x, y = tensor(x, device), tensor(y, device)
    center = x.mean(0)
    scale = x.std(0).clamp_min(0.01)
    unit = y.std().clamp_min(1.0)
    x = (x - center) / scale
    net = nn.Sequential(
        nn.Linear(x.size(1), 32),
        nn.SiLU(),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, 1),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, fused=device.type == "cuda")
    for _ in range(updates):
        idx = torch.randint(len(x), (512,), device=device, generator=random)
        err = net(x[idx]).squeeze(-1) - y[idx] / unit
        loss = err.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return {**net.state_dict(), "center": center, "scale": scale, "unit": unit}


@torch.no_grad()
def forecast(model, x):
    f = (tensor(x, model["center"].device) - model["center"]) / model["scale"]
    for layer in ("0", "2", "4"):
        f = nn.functional.linear(f, model[layer + ".weight"], model[layer + ".bias"])
        if layer != "4":
            f = nn.functional.silu(f)
    return (f.squeeze(-1) * model["unit"]).cpu().numpy()


def initial_policy(n, device, seed):
    gen = torch.Generator().manual_seed(seed)
    params = {}
    for j, (a, b) in enumerate(((8, 24), (24, 16), (16, 1))):
        params[f"w{j}"] = (torch.randn(n, a, b, generator=gen) * np.sqrt(2 / a)).to(
            device
        )
        params[f"b{j}"] = torch.zeros(n, 1, b, device=device)
    return params


def replay(net, x, targets, weight, steps):
    # Each arm has an independent 8 -> 24 -> 16 -> 1 network. One complete
    # update over its seen signals per step. No gradient from a zero-weight row.
    y, w = tensor(targets, x.device), tensor(weight, x.device)
    w = w / w.sum(1, keepdim=True).clamp_min(1.0e-6)
    for _ in range(steps):
        logits = evaluate(net.params, x)
        loss = (
            nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
            * w
        ).sum()
        net.opt.zero_grad(set_to_none=True)
        loss.backward()
        net.opt.step()


@torch.no_grad()
def decisions(params, x):
    return (evaluate(params, x) > 0).cpu().numpy()


def plans(observed, estimate):
    clear, regular, high, keys, _, _, votes = observed.transpose(2, 0, 1)
    total = clear + regular + high
    cost = clear + regular + COST * high
    y = np.stack(
        [
            (regular + high) / total.clip(1),
            (regular + COST * high) / cost.clip(1),
            votes / keys.clip(1),
            estimate > 0,
        ]
    )
    # Vote weights distinct locations equally. The learned planner only
    # rehearses a decision supported by observations and uses its expected value.
    support = np.where(estimate > 0, (regular + high) > 0, clear > 0)
    weight = np.stack([total, cost, keys, np.abs(estimate).clip(0, COST) * support])
    return y, weight


def select(mode, records, site_value, neural, old, capacity):
    """Keep only supported overrides that should improve the chosen action.
    Unseen prior keys retain their last estimate with a 50% discount.
    """
    n = len(neural)
    if mode == "off" or (mode != "all" and capacity == 0):
        return np.zeros(neural.shape, np.float32)
    freq = records.sum(2)
    sample = utility(records).astype(np.float32)
    if mode == "all":
        # Unlimited benchmark. Keep each site's cumulative difference in
        # realized costs. Ties let the network decide.
        return old + sample
    if mode == "forecast":
        supported = np.where(
            site_value > 0, records[:, :, 1:].sum(2) > 0, records[:, :, 0] > 0
        )
        signed = site_value * supported
    elif mode == "frequency":
        signed = np.sign(sample) * freq
    elif mode == "surprise":
        signed = sample / freq.clip(1)
    elif mode == "cost":
        signed = sample
    else:
        raise ValueError(mode)
    signed = np.where(freq > 0, signed, 0.5 * old)
    benefit = np.where(neural, -signed, signed)
    capacity = min(capacity, benefit.shape[1])
    chosen = np.argpartition(benefit, -capacity, axis=1)[:, -capacity:]
    cache = np.zeros(neural.shape, np.float32)
    row = np.arange(n)[:, None]
    cache[row, chosen] = np.where(benefit[row, chosen] > 0, signed[row, chosen], 0)
    return cache


def rate(num, den):
    return np.divide(num, den, out=np.full(len(den), np.nan), where=den > 0)


def metrics(logs, truth, day, policy, cache):
    # Only the evaluator can see the true causes and the next day's outcomes.
    n = len(policy)
    row = np.arange(n)[:, None]
    future = logs.visits[day + 1].astype(np.float32)
    seen = logs.visits[: day + 1].sum(axis=(0, 3)) > 0
    pattern = logs.pattern
    hits = cache != 0
    brain = policy[row, pattern]
    action = np.where(hits, cache > 0, brain)
    warning = truth.warning[row, pattern]
    local = truth.local
    clear, regular, high = future.transpose(2, 0, 1)
    volume = clear + regular + high

    def sum_rows(x):
        return x.sum(1)

    def cost(which):
        return sum_rows(np.where(which, clear, regular + COST * high))

    hidden = truth.withheld
    quiet = ~(truth.ordinary | truth.warning)
    first = warning & ~seen
    missed_cost = cost(action)
    saved = cost(brain) - missed_cost
    return {
        "cost": 1000 * missed_cost / sum_rows(volume),
        "net_cost": 1000 * cost(brain) / sum_rows(volume),
        "missed": missed_cost,
        "volume": sum_rows(volume),
        "saved": saved,
        "ordinary": rate(sum_rows(regular * action), sum_rows(regular)),
        "warning": rate(sum_rows(high * action * warning), sum_rows(high * warning)),
        "novel_warning": rate(sum_rows(high * action * first), sum_rows(high * first)),
        "withheld_warning": rate(
            sum_rows(policy * hidden * truth.warning), sum_rows(hidden * truth.warning)
        ),
        "withheld_false": rate(
            sum_rows(policy * hidden * quiet), sum_rows(hidden * quiet)
        ),
        "local": rate(sum_rows(high * action * local), sum_rows(high * local)),
        "false": rate(sum_rows(clear * action), sum_rows(clear)),
        "overrides": rate(sum_rows(volume * hits), sum_rows(volume)),
        "observed": sum_rows(seen),
        "kept": sum_rows(hits),
        "special_kept": sum_rows(local * hits),
        "one_off_kept": sum_rows(
            hits & ~local & ~warning & (logs.visits[day, :, :, 2] > 0)
        ),
    }


def nights(logs, truth, models, device, seed, steps, capacity):
    n = len(logs.pattern)
    x = tensor(INPUTS, device)[None].expand(n, -1, -1)
    warm = Learner(initial_policy(n, device, seed), 0.02)
    # Common starting skill, learned in a quiet simulation without exceptions.
    replay(warm, x, truth.ordinary, ~truth.withheld, 80)
    prior = warm.snapshot()
    fixed = decisions(prior, x)
    net = Learner({k: v.repeat(len(REPLAY), 1, 1) for k, v in prior.items()}, 0.012)
    pool = x.repeat(len(REPLAY), 1, 1)
    cache = {m: np.zeros_like(logs.pattern, dtype=np.float32) for m in METHODS}
    row = np.arange(n)[:, None]
    history = []
    saved = []
    decisions_by_day = []
    for day in range(DAYS):
        # No interaction with the simulator during the consolidation step.
        records = logs.visits[day]
        counts, signal_x, site_x = summarize(logs.pattern, records)
        transferable = forecast(models[0], signal_x)
        location = forecast(models[1], site_x)
        y, w = plans(counts, transferable)
        replay(net, pool, y.reshape(-1, PATTERNS), w.reshape(-1, PATTERNS), steps)
        policies = dict(
            zip(
                REPLAY,
                decisions(net.params, pool).reshape(len(REPLAY), n, -1),
                strict=True,
            )
        )
        policies["fixed"] = fixed
        scores = []
        # Production decisions use observed signals and records only. Test
        # scores remain outside the update and the learned forecasts.
        for name, (training, mode) in METHODS.items():
            current = policies[training]
            network = current[row, logs.pattern]
            cache[name] = select(
                mode, records, location, network, cache[name], capacity
            )
            scores.append(metrics(logs, truth, day, current, cache[name]))
        history.append({key: np.stack([s[key] for s in scores]) for key in scores[0]})
        stored = cache["adaptive"]
        indices = np.argpartition(np.abs(stored), -capacity, axis=1)[:, -capacity:]
        saved.append(np.stack((indices, stored[row, indices]), axis=-1))
        decisions_by_day.append(policies["forecast"])
        print(
            f"Night {day + 1} | held next-day costs {np.round(history[-1]['cost'].mean(1), 1)}",
            flush=True,
        )
    data = {k: np.stack([d[k] for d in history]) for k in history[0]}
    data["decisions"] = np.stack(decisions_by_day)
    data["exceptions"] = np.stack(saved)
    data["warm"] = fixed
    return data, net.snapshot()


def run(cfg):
    device = torch.device(cfg.device)
    if device.type == "cpu":
        torch.set_num_threads(4)
    cfg.out.mkdir(exist_ok=True, parents=True)
    started = sync(device)
    dev, _ = generate(cfg.development, cfg.dev_seed)
    models = []
    for i, (x, y) in enumerate(development_examples(dev)):
        model = fit_manager(x, y, device, cfg.dev_seed + i, cfg.updates)
        path = cfg.out / ("transfer.safetensors" if i == 0 else "recall.safetensors")
        save_file({k: t.cpu() for k, t in model.items()}, path)
        models.append(load_file(path, device=str(device)))
    fit = sync(device) - started
    logs, truth = generate(cfg.seeds, cfg.seed)
    print("Methods", list(METHODS), "| manager training", round(fit, 2), flush=True)
    data, weights = nights(
        logs, truth, models, device, cfg.seed, cfg.steps, cfg.capacity
    )
    end = sync(device)
    path = cfg.out / "warehouse.safetensors"
    save_file({k: t.cpu() for k, t in weights.items()}, path)
    restored = load_file(path, device="cpu")
    actual = decisions(
        restored,
        tensor(INPUTS, torch.device("cpu"))[None].expand(
            len(REPLAY) * cfg.seeds, -1, -1
        ),
    )
    np.testing.assert_array_equal(actual[-cfg.seeds :], data["decisions"][-1])
    np.savez_compressed(cfg.out / "warehouse.npz", **data)
    meta = {
        **vars(cfg),
        "out": str(cfg.out),
        "methods": list(METHODS),
        "replay": REPLAY,
        "days": DAYS,
        "seconds": end - started,
        "fit_seconds": fit,
        "hardware": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
    }
    (cfg.out / "warehouse.json").write_text(json.dumps(meta, indent=2) + "\n")
    for i, m in enumerate(METHODS):
        print(
            f"{m:22}",
            *[
                f"{np.nanmean(data[k][:, i]):6.3f}"
                for k in (
                    "cost",
                    "novel_warning",
                    "local",
                    "false",
                    "withheld_warning",
                    "withheld_false",
                    "special_kept",
                    "one_off_kept",
                )
            ],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--seeds", type=int, default=128)
    p.add_argument("--development", type=int, default=128)
    p.add_argument("--seed", type=int, default=730013)
    p.add_argument("--dev-seed", type=int, default=492164)
    p.add_argument("--updates", type=int, default=1600)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--capacity", type=int, default=CAPACITY)
    cfg = p.parse_args()
    if (
        cfg.seed == cfg.dev_seed
        or min(cfg.seeds, cfg.development, cfg.steps, cfg.capacity, cfg.updates) < 1
    ):
        p.error("Use separate development and evaluation seeds with positive counts")
    run(cfg)
