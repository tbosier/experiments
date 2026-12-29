"""Screen one eight-tick correction. Only collection needs the lander stack."""

import argparse
import hashlib
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

LANDER = Path(__file__).resolve().parent / "../../lander"
sys.path.append(str(LANDER / "reliability"))

WORLDS = ("home", "wind", "gravity", "weak")
HEIGHTS = (1.0, 0.6, 0.3, 0.12)
PILOTS = tuple(range(6))
STARTS = 64
ARMS = 1 + 3 * len(HEIGHTS)
HORIZON = 1000
RIDGE = 0.05  # penalty on standardized slopes in the mean squared loss


def starts(slot, world):
    return 174000000 + 10000 * slot + 1000 * world + np.arange(STARTS)


def random_options(seeds):
    # Independent stream per start. Sign times 1 (brake) or 2 (spin).
    return np.array(
        [
            np.random.default_rng([int(s), 73]).choice([-2, -1, 1, 2], len(HEIGHTS))
            for s in seeds
        ],
        dtype=np.int8,
    )


def corrected(obs, prev, act, gust, spin):
    """Same operations and dtypes as router.Pilot with gains (16, 8, 0)."""
    side = (act == 1) * 1.0 - (act == 3) * 1.0
    angular = obs[:, 5] - prev[:, 5] - 0.04 * side
    horiz = (
        obs[:, 2] - prev[:, 2] + 0.069 * np.sin(prev[:, 4]) * (act == 2) + 0.010 * side
    )
    spin = 0.6 * spin + 0.4 * np.clip(angular, -0.02, 0.02)
    gust = 0.8 * gust + 0.2 * np.clip(horiz, -0.014, 0.014)
    state = obs.copy()
    flying = (obs[:, 6] + obs[:, 7]) == 0
    state[:, 2] += 16 * gust * flying
    state[:, 5] += 8 * spin * flying
    return state, gust, spin


def crossings(obs, act, drift, steps):
    """Read the first descent through each level before any leg contact."""
    at = np.full((len(steps), len(HEIGHTS)), -1, np.int16)
    x = np.zeros((*at.shape, 14), np.float32)
    for i, n in enumerate(steps):
        path = obs[:n, i]
        contact = np.flatnonzero(path[:, 6:].any(axis=1))
        y = path[: contact[0] if contact.size else n, 1]
        for h, height in enumerate(HEIGHTS):
            hits = np.flatnonzero((y[:-1] > height) & (y[1:] <= height))
            if not hits.size:
                continue
            t = at[i, h] = int(hits[0]) + 1
            j = max(0, t - 16)
            dy = np.diff(path[j : t + 1, 3])
            x[i, h, :8] = path[t]
            x[i, h, 8:10] = drift[t, i]
            for k, a in enumerate((2, 0)):
                sample = dy[act[j:t, i] == a]
                x[i, h, 10 + k] = len(sample)
                if len(sample):
                    x[i, h, 12 + k] = sample.mean()
    return at, x


def sample(envs, seeds, slot, bank):
    from flights import predict

    size = len(envs)
    path = np.empty((HORIZON, size, 8), np.float32)
    commands = np.empty((HORIZON, size), np.uint8)
    drift = np.empty((HORIZON, size, 2), np.float32)
    sham = random_options(seeds)
    steps = np.zeros((size, ARMS), np.int16)
    helped = np.zeros_like(steps, dtype=np.uint8)
    end = np.zeros_like(steps, dtype=np.uint8)

    def rollout(arm, at, option):
        # Keep the original batch shape even when some starts have no branch.
        obs = np.zeros((size, 8), np.float32)
        alive = np.flatnonzero(at >= 0).tolist()
        for i in alive:
            obs[i] = envs[i].reset(seed=int(seeds[i]))[0]
        contacted = np.zeros(size, bool)
        gust = spin = 0.0
        for t in range(HORIZON):
            if not alive:
                break
            if t == 0:
                act = np.zeros(size, dtype=int)
            else:
                state, gust, spin = corrected(obs, prev, act, gust, spin)  # noqa: F821
                if arm:
                    contacted |= obs[:, 6:].any(axis=1)
                    active = (at >= 0) & (at <= t) & (t < at + 8) & ~contacted
                    active &= end[:, arm] == 0
                    helped[:, arm] += active
                    state[:, 3] -= 0.12 * np.where(
                        active & (abs(option) == 1), option, 0
                    )
                    state[:, 5] *= 1 + np.where(
                        active & (abs(option) == 2), np.sign(option), 0
                    )
                else:
                    drift[t, :, 0], drift[t, :, 1] = gust, spin
                act = predict(bank, state, slot)
            if not arm:
                path[t], commands[t] = obs, act
            elif t <= last:
                before, through = t < at, t <= at
                if not np.array_equal(
                    path[t, through], obs[through]
                ) or not np.array_equal(commands[t, before], act[before]):
                    raise RuntimeError(
                        f"Prefix mismatch in arm {arm} at tick {t} for {seeds}"
                    )
            prev = obs.copy()  # noqa: F841
            left = []
            for i in alive:
                env = envs[i]
                obs[i], r, term, trunc, _ = env.step(int(act[i]))
                if not (term or trunc):
                    left.append(i)
                    continue
                steps[i, arm] = t + 1
                if term and r == 100:
                    end[i, arm] = 1
                elif term and env.unwrapped.game_over:
                    end[i, arm] = 2
                elif term and abs(obs[i, 0]) >= 1:
                    end[i, arm] = 3
                elif trunc and not term:
                    end[i, arm] = 4
                else:
                    raise RuntimeError((seeds[i], arm, term, r, trunc))
            alive = left
        if alive or (arm and not np.array_equal(helped[:, arm] > 0, at >= 0)):
            raise RuntimeError(f"Missing terminal or intervention in arm {arm}")

    rollout(0, np.zeros(size, int), None)
    at, x = crossings(path, commands, drift, steps[:, 0])
    for h in range(len(HEIGHTS)):
        last = at[:, h].max()
        for j, option in enumerate((np.ones(size), np.full(size, 2), sham[:, h])):
            rollout(1 + 3 * h + j, at[:, h], option)
    return dict(seed=seeds, x=x, at=at, sham=sham, end=end, steps=steps, helped=helped)  # noqa: C408


def group(job):
    from flights import BATCH, NORMAL, engine, load_pilots, make

    root, slot, world, hashes = job
    bank, check = load_pilots(root)
    if hashes != check:
        raise RuntimeError("Actor files changed")
    kind = WORLDS[world]
    seeds = starts(slot, world)
    envs = [make(kind) for _ in range(BATCH)]
    try:
        if kind == "weak":
            engine.MAIN_ENGINE_POWER = NORMAL * 0.82
        return [
            sample(envs, seeds[j : j + BATCH], slot, bank)
            for j in range(0, STARTS, BATCH)
        ]
    finally:
        engine.MAIN_ENGINE_POWER = NORMAL
        for env in envs:
            env.close()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def collect(root, out, workers):
    import flights

    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    _, hashes = flights.load_pilots(root)
    jobs = [(root, p, w, hashes) for p in PILOTS for w in range(len(WORLDS))]
    batches = []
    with ProcessPoolExecutor(workers) as pool:
        for job, rows in zip(jobs, pool.map(group, jobs), strict=True):
            batches.extend(rows)
            print(
                41 + job[1],
                WORLDS[job[2]],
                round(time.perf_counter() - start, 1),
                flush=True,
            )
    raw = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
    np.savez_compressed(out / "raw.npz", **raw)
    save(
        out / "run.json",
        dict(  # noqa: C408
            actors=hashes,
            worlds=WORLDS,
            heights=HEIGHTS,
            workers=workers,
            python=platform.python_version(),
            system=platform.system(),
            machine=platform.machine(),
            numpy=np.__version__,
            gym=flights.gym.__version__,
            flights_sha256=digest(Path(flights.__file__)),
            script_sha256=digest(Path(__file__)),
            raw_sha256=digest(out / "raw.npz"),
            seconds=time.perf_counter() - start,
            episodes=int(np.count_nonzero(raw["steps"])),
            actions=int(raw["steps"].sum()),
            verified_prefixes=int((raw["at"] >= 0).sum()) * 3,
            verified_observations=int((raw["at"] + 1).sum()) * 3,
            verified_commands=int(np.maximum(raw["at"], 0).sum()) * 3,
        ),
    )


def ridge(x, y):
    """Fit per-fold standardized slopes. Return weights in raw units, bias last."""
    center, scale = x.mean(0), x.std(0)
    scale[scale == 0] = 1
    z = (x - center) / scale
    mean = y.mean(0)
    slopes = np.linalg.solve(
        z.T @ z + len(x) * RIDGE * np.eye(x.shape[1]), z.T @ (y - mean)
    )
    slopes /= scale[:, None]
    return np.vstack((slopes, mean - center @ slopes)), mean


def choose(x, available, weights, first=0, wait=True):
    """Select once, reading only the current decision and earlier abstentions."""
    selected = np.zeros(len(x), np.uint8)
    for h, w in enumerate(weights, start=first):
        pending = np.flatnonzero((selected == 0) & available[:, h])
        obs = x[pending, h]
        pred = obs @ w[:-1] + w[-1]
        if obs.shape[1] == 14:
            pred[(obs[:, 10:12] == 0).any(1), 0] = -np.inf
        threshold = np.maximum(0, pred[:, 2]) if wait else 0
        act = pred[:, :2].max(1) > threshold
        selected[pending[act]] = 1 + 3 * h + pred[act, :2].argmax(1)
    return selected


def fit(x, available, delta, pilot):
    """Each model excludes the outer pilot and every pilot awaiting an inner label."""

    @lru_cache(None)
    def suffix(ids, h):
        if h == len(HEIGHTS):
            return (), ()
        rows = np.flatnonzero(available[:, h] & np.isin(pilot, ids))
        y = np.zeros((len(rows), 3))
        y[:, :2] = delta[rows, 1 + 3 * h : 3 + 3 * h]
        if h + 1 < len(HEIGHTS):
            for p in ids:
                mask = pilot[rows] == p
                sub = rows[mask]
                later, _ = suffix(tuple(q for q in ids if q != p), h + 1)
                picked = choose(x[sub], available[sub], later, h + 1)
                y[mask, 2] = delta[sub, picked]
        w, mu = ridge(x[rows, h], y)
        later, means = suffix(ids, h + 1)
        return (w, *later), (mu, *means)

    models = [suffix(tuple(q for q in PILOTS if q != p), 0) for p in PILOTS]
    suffix.cache_clear()
    return tuple(np.array(a) for a in zip(*models))


def evaluate(raw):
    x = raw["x"].astype(float)
    available = raw["at"] >= 0
    end = raw["end"]
    n = len(end)
    world = np.arange(n) // STARTS % len(WORLDS)
    pilot = np.arange(n) // (STARTS * len(WORLDS))
    landed = (end == 1).astype(np.int8)
    delta = np.where(end != 0, landed - landed[:, :1], 0)
    weights, constant = fit(x, available, delta, pilot)
    short, _ = fit(x[:, :, :8], available, delta, pilot)
    names = ("baseline", "critic", "sham", "fixed", "no_history", "no_wait")
    choices = {k: np.zeros(n, np.uint8) for k in names}
    options = np.arange(1, ARMS).reshape(-1, 3)[:, :2]
    schedules = []
    sq = np.zeros((*available.shape, 2, 2))
    for p in PILOTS:
        hold = pilot == p
        obs, ok, w = x[hold], available[hold], weights[p]
        a = choose(obs, ok, w)
        choices["critic"][hold] = a
        choices["sham"][hold] = 3 * ((a + 2) // 3)
        choices["no_wait"][hold] = choose(obs, ok, w, wait=False)
        choices["no_history"][hold] = choose(obs[:, :, :8], ok, short[p])
        # Missing crossings have zero gain. Ties resolve in descending height order.
        best = int(options.flat[delta[~hold].sum(0)[options].argmax()])
        schedules.append(best)
        choices["fixed"][hold] = np.where(ok[:, (best - 1) // 3], best, 0)
        target = delta[hold][:, options]
        pred = np.einsum("nhf,hfk->nhk", obs, w[:, :-1, :2]) + w[:, -1, :2]
        sq[hold, :, :, 0] = (pred - target) ** 2
        sq[hold, :, :, 1] = (constant[p, :, :2] - target) ** 2

    def mse(errors):
        model, mean = errors.mean((0, 1))
        return {"critic": round(float(model), 10), "constant": round(float(mean), 10)}

    errors = mse(sq[available])
    by_height = [mse(sq[available[:, h], h]) for h in range(len(HEIGHTS))]
    rows = np.arange(n)
    outcome = {k: end[rows, a] for k, a in choices.items()}
    if any((v == 0).any() for v in outcome.values()):
        raise ValueError("Selected an absent branch")
    success = {k: v == 1 for k, v in outcome.items()}

    def rates(mask):
        return {k: round(float(v[mask].mean() * 100), 6) for k, v in success.items()}

    cost = {}
    for k, a in choices.items():
        cost[k] = {
            "landed": int(success[k].sum()),
            "impacts": int((outcome[k] == 2).sum()),
            "saved": int((success[k] & ~success["baseline"]).sum()),
            "spoiled": int((~success[k] & success["baseline"]).sum()),
            "interventions": int((a != 0).sum()),
            "ticks": int(raw["helped"][rows, a].sum()),
            "actions": int(raw["steps"][rows, a].sum()),
        }
    gains = {k: cost["critic"]["landed"] - cost[k]["landed"] for k in names}
    calm = world == 0
    home = int(success["critic"][calm].sum() - success["baseline"][calm].sum())
    tests = {
        "baseline": 100 * gains["baseline"] >= 5 * n,
        "sham": 100 * gains["sham"] >= 5 * n,
        "fixed": gains["fixed"] > 0,
        "mse": errors["critic"] < errors["constant"],
        "calm": 100 * home >= -int(calm.sum()),
    }
    report = {
        "n": n,
        "opportunities": available.sum(0).tolist(),
        "no_crossing": int((~available.any(1)).sum()),
        "ridge": RIDGE,
        "margin": 0,
        "fixed_arms": schedules,
        "mse": errors,
        "mse_by_height": by_height,
        "landing_pct": rates(rows),
        "world_pct": {k: rates(world == i) for i, k in enumerate(WORLDS)},
        "pilot_pct": {str(p + 41): rates(pilot == p) for p in PILOTS},
        "counts": cost,
        "gain_pp": {
            k: round(100 * v / n, 6) for k, v in gains.items() if k != "critic"
        },
        "calm_gain_pp": round(100 * home / int(calm.sum()), 6),
        "gates": tests,
        "advance": all(tests.values()),
    }
    return report, dict(weights=weights, constant=constant, short=short, **choices)


def verify(raw, run):
    at, steps, end = raw["at"], raw["steps"], raw["end"]
    seeds = np.concatenate([starts(p, w) for p in PILOTS for w in range(len(WORLDS))])
    np.testing.assert_array_equal(seeds, raw["seed"])
    np.testing.assert_array_equal(random_options(seeds), raw["sham"])
    branch = np.repeat(at, 3, axis=1)
    np.testing.assert_array_equal(end[:, 1:] > 0, branch >= 0)
    np.testing.assert_array_equal(steps > 0, end > 0)
    np.testing.assert_array_equal(raw["helped"][:, 1:] > 0, branch >= 0)
    if (
        np.any((end[:, 0] == 0) | (end[:, 0] > 4))
        or np.any(end > 4)
        or np.any(at >= steps[:, :1])
        or np.any(steps > HORIZON)
        or np.any(branch + raw["helped"][:, 1:] > steps[:, 1:])
        or np.any(raw["helped"] > 8)
        or not np.isfinite(raw["x"]).all()
    ):
        raise ValueError("Invalid episode data")
    # Positive shams exactly replicate one real branch.
    i, h = np.nonzero(raw["sham"] > 0)
    for name in ("end", "steps", "helped"):
        a = raw[name]
        np.testing.assert_array_equal(a[i, 3 * h + 3], a[i, 3 * h + raw["sham"][i, h]])
    expected = [
        np.count_nonzero(steps),
        steps.sum(),
        (branch >= 0).sum(),
        (branch + 1).sum(),
        np.maximum(branch, 0).sum(),
    ]
    np.testing.assert_array_equal(
        expected,
        [
            run[k]
            for k in (
                "episodes",
                "actions",
                "verified_prefixes",
                "verified_observations",
                "verified_commands",
            )
        ],
    )


def score(out, audit):
    start = time.perf_counter()
    run = json.loads((out / "run.json").read_text())
    if digest(out / "raw.npz") != run["raw_sha256"]:
        raise ValueError("Raw checksum mismatch")
    with np.load(out / "raw.npz", allow_pickle=False) as f:
        raw = dict(f)
    verify(raw, run)
    report, fitted = evaluate(raw)
    result, params = out / "report.json", out / "fit.npz"
    if audit:
        previous = json.loads(result.read_text())
        previous.pop("fit_seconds")
        if previous != report:
            raise ValueError("Recomputed report differs")
        with np.load(params, allow_pickle=False) as saved:
            for k, v in fitted.items():
                np.testing.assert_allclose(saved[k], v, atol=1e-10, rtol=1e-10)
    else:
        np.savez_compressed(params, **fitted)
        save(result, dict(fit_seconds=time.perf_counter() - start, **report))
    print("audit OK" if audit else "fit", report["landing_pct"], report["gates"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=LANDER / "adaptation/results")
    p.add_argument("--out", type=Path, default=Path("results/b"))
    p.add_argument("--workers", type=int, default=4)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--collect-only", action="store_true")
    mode.add_argument("--fit", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = p.parse_args()
    if not (args.fit or args.audit):
        collect(args.root, args.out, args.workers)
    if not args.collect_only:
        score(args.out, args.audit)


if __name__ == "__main__":
    main()
