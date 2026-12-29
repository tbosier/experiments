"""Independent failure cases, replay tests and model-isolation checks. No simulator."""

import argparse
import json
from pathlib import Path
from trace import tasks

import numpy as np
from belief import Belief
from gates import allow, groups
from rescue import evaluate
from sign import SIDE, Wiring
from single import Single


def ambiguity():
    """Immediate reversal and ordinary lag give identical spin on this input."""
    for cls, name, size in (
        (Wiring, "three", 9),
        (Wiring, "best", 136),
        (Wiring, "vote", 136),
        (Belief, "hmm", 40),
        (Belief, "imm", 104),
        (Single, "repeat", 8),
        (Single, "feasible", 8),
    ):
        m = cls(1, name)
        if cls == Wiring:
            m.sent[:] = -1
        elif cls == Belief:
            m.issued[:] = 3
        else:
            m.current[:] = 3
        obs = np.zeros((1, 8), np.float32)
        first = None
        for t, a in enumerate([1, 3] * 5):
            sent = m.decide(obs, np.array([a]))
            if m.flip[0]:
                first = t
                break
            assert sent[0] == a
            obs[0, 5] -= 0.04 * SIDE[a]
        # A negative control. The three-reading heuristic cannot resolve this alias.
        assert first == (3 if name == "three" else None), (name, first)
        assert (
            sum(v.nbytes for v in vars(m).values() if isinstance(v, np.ndarray)) == size
        )
    print("Pure alternation fools the cheap comparator after three informative ticks.")


def replay(root):
    """Independently compute the first swap by counting consecutive valid signs."""
    with np.load(root / "trace.npz", allow_pickle=False) as data:
        cmd, y, length = data["issued"], data["change"], data["length"]
    dev, test = groups(root, "dev"), groups(root, "test")
    index = 0
    count = 0
    for _, slot, w, rows in tasks(root, None):
        cell = (dev if w in ("reverse", "combined") else test)[w, "three"]
        actual = {r["start"]: r for r in cell if r["pilot"] == 41 + slot}
        for row in rows:
            n = int(length[count])
            change = y[index : index + n]
            direction = SIDE[cmd[index : index + n]]
            valid = np.flatnonzero((abs(change) > 0.012) & (direction != 0))
            opposite = direction[valid] * change[valid] < 0
            match = np.flatnonzero(opposite[:-2] & opposite[1:-1] & opposite[2:])
            first = int(valid[match[0] + 2] + 1) if len(match) else -1
            r = actual[row["start"]]
            assert (first >= 0) == bool(r["flipped"])
            if w in ("reverse", "combined"):
                assert first == r["detected"] and not r["early"]
            index += n
            count += 1
    assert count == len(length) and index == len(cmd)
    print(
        "Reproduced first-remap indicators on",
        count,
        "traces and detection ticks on both fault sets.",
    )


def isolation(root):
    with np.load(root / "raw.npz", allow_pickle=False) as data:
        raw = dict(data)
    with np.load(root / "fit.npz", allow_pickle=False) as data:
        fitted = dict(data)
    # Change every terminal outcome for one outer pilot at a time. Its choices,
    # learned parameters and training-selected schedule must remain unchanged.
    result = json.loads((root / "report.json").read_text())
    for pilot, part in enumerate(np.split(np.arange(len(raw["end"])), 6)):
        end = raw["end"].copy()
        end[part] = np.where(end[part] == 0, 0, np.where(end[part] == 1, 2, 1))
        report, changed = evaluate({**raw, "end": end})
        assert report["fixed_arms"][pilot] == result["fixed_arms"][pilot]
        for k, v in changed.items():
            i = pilot if len(v) == 6 else part
            np.testing.assert_allclose(v[i], fitted[k][i], atol=1e-10, rtol=1e-10)
    print(
        "Changing held-out outcomes left all six pilots' intervention choices unchanged."
    )


def stopped(root):
    for stage, method in (
        ("test", "best"),
        ("test", "vote"),
        ("confirm", "imm"),
        ("confirm", "hmm"),
        ("pair", "feasible"),
        ("fresh", "repeat"),
    ):
        try:
            allow(root, stage, method)
        except ValueError:
            continue
        raise AssertionError((stage, method))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results"))
    d = p.parse_args().root
    ambiguity()
    replay(d / "a")
    isolation(d / "b")
    stopped(d / "a")
