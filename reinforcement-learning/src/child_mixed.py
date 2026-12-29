"""One jointly trained network versus one sequential network, with equal practice costs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import child_agent as ca
from child_world import TOWNS, N, Trip, World, simulate
from childhood import clock, sequences

SEEDS = tuple(range(1201, 1225))
STOP_SEEDS = tuple(range(1301, 1325))
WIDE = 249
LESSONS = 16
SHARED = 20
MATCH = 27
EXTRA = 64
BUDGET = 19200
METHODS = ("mixed", "wide", "prep_mixed", "sequence", "sleep")


def schedule(seed):
    """Always include each town and both tides. Index pairs, then expand to trips."""
    rng = np.random.default_rng(563621 + seed)

    # Every five full updates have 48 visits per town. Across 20 that is 192.
    def blocks(n):
        return np.concatenate([rng.permutation(N) for _ in range(n)])

    first = blocks(96)
    # 60 additional visits per town plus six visits on eight-action routes
    # spend exactly the actions the prepared agents used on childhood.
    longer = [i for i, p in enumerate(TOWNS) if 4 in p]
    extra = (EXTRA - MATCH) * ca.LANES // 2
    rest = np.r_[
        blocks(30),
        rng.choice(longer, size=3, replace=False),
        blocks((extra + N - 1) // N)[:extra],
    ]
    towns = np.repeat(np.r_[first, rest], 2)
    sizes = [ca.LANES] * SHARED + [86] * 5 + [88] * 2 + [ca.LANES] * (EXTRA - MATCH)
    stop = np.cumsum([0, *sizes])
    assert stop[-1] == len(towns)
    h = np.array([7 + int(4 in p) for p in TOWNS])
    assert h[towns[: stop[SHARED]]].sum() == BUDGET - LESSONS * 288
    assert h[towns[: stop[MATCH]]].sum() == BUDGET
    mixed = np.split(np.arange(len(towns)), stop[1:-1])
    early = towns[: stop[SHARED]]
    order = sequences([seed])[0]
    grouped = [idx for t in order for idx in np.split(np.flatnonzero(early == t), 2)]
    return towns, mixed, grouped, order


def slice_trip(trip, index):
    return Trip(
        *(v[:, index] if torch.is_tensor(v) else v for v in vars(trip).values())
    )


def evaluate(world, state, test, batch):
    """Reuse the same policy for every town. The town appears only at the ferry."""
    choices = ca.logits(state, world).argmax(-1).expand(N, -1)
    rates = simulate(world, test, choices)[0]
    assert test.route.size(1) == batch
    return rates


class Draws:
    def __init__(self, world, rules, seed):
        dev = world.device
        towns, mixed, grouped, self.order = schedule(seed)
        self.mixed = [torch.as_tensor(t, device=dev) for t in mixed]
        self.grouped = [torch.as_tensor(t, device=dev) for t in grouped]
        g = world.generator(191321 + seed)
        self.trips = world.draw(
            torch.tensor(towns, device=dev)[None], rules, len(towns), g
        )
        self.coins = torch.rand(10, 1, len(towns), generator=g, device=dev)
        # Generation of the fixed, shared initial conditions is outside the timer.
        # Policy-dependent movements, responses, reward and PPO are inside it.
        self.test = world.draw(
            torch.arange(N, device=dev),
            rules.expand(N, -1),
            ca.TEST,
            world.generator(332432 + seed),
            2,
        )
        self.val = world.draw(
            torch.arange(N, device=dev),
            rules.expand(N, -1),
            ca.VALID,
            world.generator(481031 + seed),
            1,
        )


def prepare(world, base, rules, seed):
    tick = clock(world.device)
    actor, count = ca.childhood(world, base, rules, steps=LESSONS, seed=241971 + seed)
    secs = clock(world.device) - tick
    assert count.sum().item() == LESSONS * 288
    return actor, count, secs


def fit(world, draws, base, prepared, name, first_pass=False):
    dev = world.device
    sequential = name in ("sequence", "sleep")
    mixed = name in ("mixed", "wide")
    steps = EXTRA if mixed else SHARED
    chosen = MATCH if mixed else SHARED
    offline = name == "sleep"
    if mixed:
        state = base
        prep_s = 0.0
    else:
        state, count, prep_s = prepared
    init_bytes = ca.bytes_per_agent(state)
    online_s = sleep_s = validation_s = 0.0
    if offline:
        tick = clock(dev)
        bank = ca.traces(world, state, count)
        sleep_s = clock(dev) - tick
    validation = []
    seen = torch.zeros((), device=dev)
    actions = []
    times = []
    batches = draws.grouped if sequential else draws.mixed
    for i, index in enumerate(batches[:steps]):
        tick = clock(dev)
        if i == 0 or (sequential and i % 2 == 0):
            learner = ca.Learner(state, world)
        trip = slice_trip(draws.trips, index)
        learner.update(trip, draws.coins[:, :, index])
        state = learner.w
        online_s += clock(dev) - tick
        if offline and i % 2 == 1:
            tick = clock(dev)
            state = ca.snapshot(state)
            bank = bank + ca.traces(world, state, learner.count)
            state = ca.Sleep(state, world, bank).practice(ca.NIGHT)
            sleep_s += clock(dev) - tick
        times.append((prep_s, online_s, sleep_s))
        seen = seen + trip.actions().sum()
        actions.append(seen + (0 if mixed else LESSONS * 288))
        if first_pass:
            tick = clock(dev)
        validation.append(evaluate(world, state, draws.val, ca.VALID))
        if first_pass:
            passed = bool((validation[-1] >= ca.TARGET).all().item())
            validation_s += clock(dev) - tick
            if passed or i + 1 == chosen:
                chosen = i + 1
                test = evaluate(world, state, draws.test, ca.TEST)
                break
            continue
        if i + 1 == chosen:
            test = evaluate(world, state, draws.test, ca.TEST)
        if i + 1 == SHARED:
            common = evaluate(world, state, draws.test, ca.TEST)
    counts = torch.stack(actions).cpu().numpy()
    result = {
        "steps": chosen,
        "parameters": init_bytes // 4,
        "prep": 0 if mixed else LESSONS,
        "offline": N * ca.NIGHT if offline else 0,
        "times": np.array(times),
        "actions": counts,
        "validation": torch.stack(validation).cpu().numpy(),
        "test": test.cpu().numpy(),
    }
    if first_pass:
        result.update(
            passed=passed,
            validation_s=validation_s,
            validation_actions=int(draws.val.actions().sum().item()) * chosen,
        )
    else:
        assert counts[chosen - 1] == BUDGET
        result.update(
            common=common.cpu().numpy(),
            end=evaluate(world, state, draws.test, ca.TEST).cpu().numpy(),
        )
    return result


def run(out, device, seeds, first_pass=False):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    world = World(device)
    methods = METHODS[:3] if first_pass else METHODS
    cfg = {
        "seeds": seeds,
        "methods": methods,
        "width": ca.WIDTH,
        "large": WIDE,
        "budget": BUDGET,
        "extra": EXTRA,
        "shared": SHARED,
        "target": ca.TARGET,
        "test": ca.TEST,
        "valid": ca.VALID,
        "epochs": ca.EPOCHS,
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "CPU",
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for i, seed in enumerate(seeds):
        base = ca.initial([seed], device)
        big = ca.initial([seed], device, WIDE)
        rules = torch.randint(
            2, (1, 2 * N), generator=torch.Generator().manual_seed(452921 + seed)
        ).to(device)
        draws = Draws(world, rules, seed)
        if i == 0:
            for start in (base, big):
                a, c = ca.childhood(world, start, rules, steps=2)
                ca.Sleep(a, world, ca.traces(world, a, c)).practice(2)
                agent = ca.Learner(a, world)
                ix = draws.mixed[0]
                agent.update(slice_trip(draws.trips, ix), draws.coins[:, :, ix])
                evaluate(world, a, draws.val, ca.VALID)
        prepared = prepare(world, base, rules, seed)
        data = {"order": draws.order}
        for name in np.random.default_rng(63324 + seed).permutation(methods):
            result = fit(
                world,
                draws,
                big if name == "wide" else base,
                prepared,
                name,
                first_pass,
            )
            data.update({name + "_" + key: value for key, value in result.items()})
        np.savez_compressed(out / f"{seed}.npz", **data)
        print(
            seed,
            "test",
            [round(float(data[m + "_test"].mean()), 3) for m in methods],
            "s",
            [
                round(data[m + "_times"][data[m + "_steps"] - 1].sum().item(), 3)
                for m in methods
            ],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--first-pass",
        action="store_true",
        help="Stop each joint model when every town passes validation, or at the action limit.",
    )
    args = parser.parse_args()
    seeds = args.seeds or (STOP_SEEDS if args.first_pass else SEEDS)
    run(args.out, torch.device(args.device), seeds, args.first_pass)
