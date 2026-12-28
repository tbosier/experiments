"""Rebind Boolean programs to permuted and inverted sensors using only past visits."""

import itertools
from collections import deque

import numpy as np

from sleep_world import CAPACITY, COST, PATTERNS, SIGNALS, group, utility


def variants(rule, limit=65536):
    """Orbit of an eight-input function under signed permutations.

    Adjacent transpositions plus negating the first coordinate generate all
    possibilities. Equal truth vectors have equal successors, so expand once.
    Signed one-based indices identify the corresponding call arguments.
    """
    rule = np.asarray(rule, dtype=bool)
    if rule.shape != (PATTERNS,):
        raise ValueError("Expected a Boolean function of 8 sensors")
    dims = SIGNALS.shape[1]
    identity = tuple(range(1, dims + 1))
    candidates = [(-1, *identity[1:])]
    for j in range(dims - 1):
        swap = list(identity)
        swap[j : j + 2] = swap[j : j + 2][::-1]
        candidates.append(tuple(swap))

    def permute(args):
        columns = np.array(
            [SIGNALS[:, abs(k) - 1].astype(int) ^ int(k < 0) for k in args]
        )
        return (1 << np.arange(dims)) @ columns

    index = np.stack([permute(a) for a in candidates])
    queue = deque([(rule, identity)])
    seen = {rule.tobytes()}
    values = []
    bindings = []
    while queue:
        current, binding = queue.popleft()
        values.append(current)
        bindings.append(binding)
        for transformed, move in zip(current[index], candidates, strict=True):
            key = transformed.tobytes()
            if key in seen:
                continue
            if len(seen) >= limit:
                raise ValueError("Too many variants for exhaustive rebinding")
            seen.add(key)
            mapped = tuple(
                move[abs(a) - 1] if a > 0 else -move[-a - 1] for a in binding
            )
            queue.append((transformed, mapped))
    return np.stack(values), np.asarray(bindings)


def vote(pattern, visits):
    # One vote per distinct location. Repeated failures at one key should
    # not alone define a general rule for every site with those sensors.
    clear, ordinary, urgent = visits.astype(np.int64).transpose(2, 0, 1)
    return group(pattern, [np.sign(ordinary + urgent - clear)])[:, :, 0]


def bind(choices, evidence):
    # Maximize agreement with the observations over all distinct labelings.
    gain = choices @ evidence.T
    best = gain.argmax(0)
    ties = (gain == gain.max(0)).sum(0)
    return best, ties


def guarded(pattern, history, validation, candidate, ties):
    """Only a uniquely identified rule that matches or beats majority on
    newly visited validation sites is eligible for deployment."""
    baseline = vote(pattern, history) > 0
    new = history.sum(2) == 0
    probes = validation * new[:, :, None]
    advantage = utility(probes)
    row = np.arange(len(pattern))[:, None]
    delta = (candidate[row, pattern].astype(int) - baseline[row, pattern]) * advantage
    return (ties == 1) & (probes.sum((1, 2)) > 0) & (delta.sum(1) >= 0)


def check_memory(spec):
    for name, lower, upper in (
        ("min_incidents", 1, 30),
        ("min_days", 1, 3),
        ("max_clear_percent", 0, 100),
    ):
        if type(spec.get(name)) is not int or not lower <= spec[name] <= upper:
            raise ValueError(f"Invalid {name}")
    if spec.get("rank_by") not in {"incidents", "days", "net_cost"}:
        raise ValueError("Invalid priority")
    if len(spec) != 4:
        raise ValueError("Unexpected memory setting")


def remember(pattern, days, policy, spec, capacity=CAPACITY):
    check_memory(spec)
    if not 0 <= capacity <= pattern.shape[1]:
        raise ValueError("Invalid capacity")
    clear, ordinary, incidents = days.sum(0, dtype=np.int64).transpose(2, 0, 1)
    distinct = (days[:, :, :, 2] > 0).sum(0)
    total = clear + ordinary + incidents
    eligible = (incidents >= spec["min_incidents"]) & (distinct >= spec["min_days"])
    eligible &= 100 * clear <= spec["max_clear_percent"] * total
    row = np.arange(len(pattern))[:, None]
    eligible &= ~policy[row, pattern]
    ranking = {
        "incidents": incidents,
        "days": distinct,
        "net_cost": COST * incidents - clear,
    }[spec["rank_by"]]
    top = np.argsort(-np.where(eligible, ranking, -np.inf), axis=1, kind="stable")[
        :, :capacity
    ]
    saved = np.zeros_like(pattern, bool)
    saved[row, top] = eligible[row, top]
    return saved


def cost(pattern, future, policy, cache=None):
    action = policy[np.arange(len(pattern))[:, None], pattern]
    if cache is not None:
        action = np.where(cache != 0, cache > 0, action)
    clear, ordinary, high = future.astype(np.int64).transpose(2, 0, 1)
    return (
        1000
        * np.where(action, clear, ordinary + COST * high).sum(1)
        / future.sum((1, 2))
    )


def prefixes(day, checkpoints, seed):
    """Random prefixes of the same first-day visit stream for every method."""
    n, sites, outcomes = day.shape
    indexes = np.arange(sites * outcomes)
    order = [
        np.random.default_rng([seed, i]).permutation(np.repeat(indexes, day[i].ravel()))
        for i in range(n)
    ]
    for k in checkpoints:
        if min(map(len, order)) < k:
            raise ValueError("Budget exceeds visits")
        yield np.stack(
            [
                np.bincount(a[:k], minlength=len(indexes)).reshape(sites, outcomes)
                for a in order
            ]
        )


def specialization(name, params, template="w0"):
    if sorted(abs(x) for x in params) != list(range(1, 9)):
        raise ValueError("Invalid sensor binding")
    args = ",".join(f"x{i}" for i in range(8))
    passed = ",".join(("~" if k < 0 else "") + f"x{abs(k) - 1}" for k in params)
    return f"{name}({args}) = {template}({passed})"


def study(logs, truth, choices, seed):
    """Learning curves before validation. The simulator truth scores fits only."""
    checkpoints = [32, 64, 128, 256, 512, 1024]
    pattern = logs.pattern
    target = truth.ordinary | truth.warning
    n = len(pattern)
    rows = np.arange(n)
    hidden = truth.withheld & truth.warning
    reserved = hidden.argmax(1)
    keys = np.arange(PATTERNS)
    # Invertible Gray code mixes neighboring bits, outside the assumed
    # class of sensor permutations. Same histories, costs and withheld cases.
    transformed = keys ^ (keys >> 1)
    history = logs.visits[:3].sum(0)
    curve = []
    for current in itertools.chain(
        prefixes(logs.visits[0], checkpoints, seed), [logs.visits[0], history]
    ):
        evidence = vote(pattern, current)
        best, ties = bind(choices, evidence)
        predicted = choices[best].astype(bool)
        majority = evidence > 0
        same = (predicted == target).all(1)
        curve.append(
            np.stack(
                [
                    same,
                    ties == 1,
                    (ties == 1) & same,
                    predicted[rows, reserved],
                    (majority == target).mean(1),
                    (predicted == target).mean(1),
                    ties,
                ],
                axis=1,
            )
        )
    passed = guarded(pattern, history, logs.visits[3], predicted, ties)
    changed = transformed[pattern]
    altered, alt_ties = bind(choices, vote(changed, history))
    alt_predictions = choices[altered].astype(bool)
    allowed = guarded(changed, history, logs.visits[3], alt_predictions, alt_ties)
    fallback = vote(changed, history) > 0
    alt_target = target[:, np.argsort(transformed)]
    return {
        "budgets": np.array([str(k) for k in checkpoints] + ["Day 1", "Day 3"]),
        "curve": np.stack(curve),
        "best": best,
        "admit": passed,
        "shift_correct": (alt_predictions == alt_target).all(1),
        "shift_admit": allowed,
        "shift_unique": alt_ties == 1,
        "shift_cost": cost(changed, logs.visits[6], alt_predictions),
        "shift_vote": cost(changed, logs.visits[6], fallback),
        "shift_guarded": cost(
            changed,
            logs.visits[6],
            np.where(allowed[:, None], alt_predictions, fallback),
        ),
        "day4_vote": cost(pattern, logs.visits[3], majority),
        "day4_reused": cost(pattern, logs.visits[3], predicted),
        "day4_frozen": cost(
            pattern,
            logs.visits[3],
            np.broadcast_to(choices[0].astype(bool), (n, PATTERNS)),
        ),
        "withheld_warning": predicted[rows, reserved],
        "day3_prediction": predicted,
    }
