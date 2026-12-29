"""Held-out diagnosis with no visible clock or fault channel in the autonomous arms."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from arena import GPU, LENGTH, now
from benchmark import SEEDS, transforms
from gait import (
    EXTRA_SHOVE,
    FRAME,
    ONSET,
    SCENES,
    STREAMS,
    Replay,
    begin,
    detector,
    features,
    finish,
    signature,
)
from safetensors.torch import load_file
from train import capture

STARTS = 512
# Same action graph in every arm. The first four modes read the passive alarm.
PASSIVE, PROBE, IGNORE, RETAIN, UNCHANGED, ORACLE = range(6)
RULES = {"passive": PASSIVE, "probe": PROBE, "ignore": IGNORE, "retain": RETAIN}
ARMS = {
    "unchanged": UNCHANGED,
    **RULES,
    **{f"early_{k}": v for k, v in RULES.items()},
    "oracle": ORACLE,
}
FIELDS = (
    "distance",
    "fall",
    "outside",
    "feet",
    "pass",
    "max_lateral",
    "onset",
    "first_fall",
    "alarm",
    "alarm_side",
    "confidence",
    "pulses",
    "left_response",
    "right_response",
    "decision",
    "decision_side",
    "extra_shove",
)


class Monitor:
    """One-shot controller. Internal steps count consecutive signs and probe stages."""

    def __init__(self, n, net, mean, scale, cutoff):
        self.net, self.mean, self.scale, self.cutoff = net, mean, scale, cutoff
        self.mode = torch.tensor(PASSIVE, device=GPU)
        self.need = torch.tensor(3, device=GPU)
        self.obs_map, self.act_map = transforms(GPU)
        self.pulse = torch.zeros(12, device=GPU)
        self.pulse[2] = self.pulse[5] = -0.6
        self.columns = torch.tensor([27, 30], device=GPU)
        self.state = torch.zeros((n, 6), device=GPU, dtype=torch.long)
        (
            self.previous,
            self.count,
            self.phase,
            self.alarm_side,
            self.pulses,
            self.chosen,
        ) = self.state.unbind(1)
        self.confidence = torch.zeros(n, device=GPU)
        self.response = torch.zeros(n, 2, device=GPU)

    def reset(self, mode, streak):
        self.state.zero_()
        self.confidence.zero_()
        self.response.zero_()
        self.mode.fill_(mode)
        self.need.fill_(streak)

    def command(self, x, actor, oracle_side):
        # Ground truth is masked to zero everywhere except in the oracle arm.
        reflect = ((self.chosen == 2) | (oracle_side == 2))[:, None]
        act = actor(torch.where(reflect, x @ self.obs_map, x)).tanh()
        gait = torch.where(reflect, act @ self.act_map, act)
        return torch.where(
            (self.phase == 1)[:, None],
            self.pulse,
            torch.where((self.phase == 2)[:, None], -self.pulse, gait),
        )

    def update(self, x, a, y, live):
        # Called after the step. Decisions first influence the next command.
        prob, side = (
            self.net((features(x, a, y) - self.mean) / self.scale).softmax(1).max(1)
        )
        label = torch.where(prob >= self.cutoff, side, 0)
        self.count.copy_(torch.where(label == self.previous, self.count + 1, 1))
        self.previous.copy_(label)
        trigger = (
            live
            & (self.mode < UNCHANGED)
            & (self.alarm_side == 0)
            & (label != 0)
            & (self.count >= self.need)
        )
        self.alarm_side.copy_(torch.where(trigger, label, self.alarm_side))
        self.confidence.copy_(torch.where(trigger, prob, self.confidence))
        flex = self.phase == 1
        extend = self.phase == 2
        self.pulses.add_((flex | extend).long())
        # Recover the same clipped proprioceptive velocities that the actor sees.
        diff = (y - x).index_select(1, self.columns) / 0.06
        self.response.copy_(torch.where(extend[:, None], diff, self.response))
        left, right = diff.unbind(1)
        sensed = torch.where(
            (right < 5) & (left > right + 2),
            2,
            torch.where((left < 5) & (right > left + 2), 1, 0),
        )
        tested = torch.where(
            self.mode == PROBE,
            sensed,
            torch.where(self.mode == RETAIN, self.alarm_side, 0),
        )
        finish = live & extend
        commit = (trigger & (self.mode == PASSIVE)) | finish
        result = torch.where(finish, tested, self.alarm_side)
        self.chosen.copy_(torch.where(commit, result, self.chosen))
        self.phase.copy_(
            torch.where(
                live & flex, 2, torch.where(trigger & (self.mode != PASSIVE), 1, 0)
            )
        )
        return trigger, commit


@torch.no_grad()
def test(dev, out, smoke):
    out.mkdir(exist_ok=False, parents=True)
    cfg = json.loads((dev / "development.json").read_text())
    path = dev / "detector.safetensors"
    if signature(path) != cfg["detector"]:
        raise ValueError("The detector and calibration record differ")
    start, meta = begin()
    if meta["actors"] != cfg["actors"]:
        raise ValueError("Actor set changed since development")
    n = 24 if smoke else STARTS
    seeds = [51] if smoke else list(SEEDS)
    r = Replay("calibrate" if smoke else "test", n)
    e = r.e
    params = load_file(path, device="cuda:0")
    mean, scale = params.pop("mean"), params.pop("scale")
    net = detector()
    net.load_state_dict(params)
    net.eval()
    selected = cfg["selected"]
    m = Monitor(e.n, net, mean, scale, selected["cutoff"])
    timestamps = torch.zeros((e.n, 3), device=GPU, dtype=torch.int32)
    first_fall, alarm, decision = timestamps.unbind(1)

    def step():
        x = e.observation()
        oracle = torch.where(
            (m.mode == ORACLE) & (e.age >= r.onset) & (r.side > 0) & (r.side < 5),
            1 + (r.side - 1) % 2,
            0,
        )
        oracle_now = (oracle > 0) & (e.age == r.onset) & (~e.failed)
        a = m.command(x, r.actor, oracle)
        r.advance(a)
        trigger, commit = m.update(x, a, e.observation(), ~e.failed)
        first_fall.copy_(torch.where(e.failed & (first_fall < 0), e.age, first_fall))
        alarm.copy_(torch.where(trigger, e.age, alarm))
        decision.copy_(
            torch.where(oracle_now, e.age - 1, torch.where(commit, e.age, decision))
        )
        m.chosen.copy_(torch.where(oracle_now, oracle, m.chosen))

    graph, _ = capture(step)
    setup = now() - start
    result = []
    timings = []
    for s in seeds:
        current = {}
        order = list(ARMS)
        offset = s % len(order)
        for name in order[offset:] + order[:offset]:
            r.reset(s)
            m.reset(ARMS[name], 1 if name.startswith("early_") else selected["streak"])
            timestamps.fill_(-1)
            t = now()
            for _ in range(LENGTH):
                graph.replay()
            elapsed = now() - t
            e.check()
            record = torch.stack(
                [
                    r.onset,
                    first_fall,
                    alarm,
                    m.alarm_side,
                    m.confidence,
                    m.pulses,
                    *m.response.unbind(1),
                    decision,
                    m.chosen,
                    r.disturbance,
                ],
                1,
            )
            current[name] = (
                torch.cat([e.outcomes(), record], 1)
                .cpu()
                .numpy()
                .reshape(n, r.groups, -1)
            )
            timings.append([s, name, elapsed])
        result.append(np.stack([current[k] for k in ARMS]))
        print(
            s,
            {k: round(float(v[:, 2, 4].mean()), 3) for k, v in current.items()},
            flush=True,
        )
    raw = np.stack(result)
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite results")
    file = out / "trials.npz"
    np.savez_compressed(file, raw=raw)
    meta.update(
        arms=list(ARMS),
        fields=FIELDS,
        scenes=SCENES[: r.groups],
        seeds=seeds,
        sample=n,
        streams=STREAMS,
        step_s=FRAME,
        onset=ONSET,
        extra_shove=EXTRA_SHOVE,
        setup_s=setup,
        timings=timings,
        rollout_s=sum(m[2] for m in timings),
        detector=cfg["detector"],
        selected=selected,
        archive_bytes=file.stat().st_size,
        archive_sha256=signature(file),
        smoke=smoke,
    )
    finish(meta, start)
    (out / "test.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Total", meta["total_s"], "s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dev", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Only 24 calibration starts, three conditions, seed 51",
    )
    args = p.parse_args()
    test(args.dev, args.out, args.smoke)
