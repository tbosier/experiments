"""One policy, one pulse, two possible control frames."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from arena import GPU, LENGTH, Arena, now
from benchmark import SEEDS, mirror, transforms
from robot import configure
from safetensors.torch import load_file
from train import capture, model

ARMS = ("original", "probe", "infer", "known_probe", "known")
TIMES = (0, 60)
SAMPLE = 512


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/walk"))
    p.add_argument("--out", type=Path)
    p.add_argument("--double", action="store_true")
    args = p.parse_args()
    args.out = args.out or Path("runs/double" if args.double else "runs/diagnosis")
    times = (60,) if args.double else TIMES
    arms = (*ARMS, "single") if args.double else ARMS
    configure()
    t = now()
    e = Arena(SAMPLE * 3)
    group = e.i % 3  # intact, left off, right off
    is_right = (group == 2)[:, None]
    obs_map, act_map = transforms(GPU)
    reflect = torch.zeros_like(is_right)
    actor = model(12)
    e.restart(37, False)

    def step():
        x = e.observation()
        x = torch.where(reflect, x @ obs_map, x)
        a = actor(x).tanh()
        e.advance(torch.where(reflect, a @ act_map, a))

    graph, _ = capture(step)
    args.out.mkdir(parents=True, exist_ok=False)
    info = {"sample": SAMPLE, "setup": now() - t, "checks": []}
    v = torch.tensor([8, 11], device=GPU)
    trace = {}
    for seed in SEEDS:
        weights = load_file(
            args.root / str(seed) / "from_mixed" / "160.safetensors", device="cuda:0"
        )
        actor.load_state_dict(weights)
        second = model(12)
        second.load_state_dict(mirror(weights))
        x = torch.randn(64, 51, device=GPU)
        torch.testing.assert_close(
            second(x), actor(x @ obs_map) @ act_map, rtol=1e-4, atol=1e-5
        )
        results = {}
        for onset in times:
            for arm in arms:
                test_id = f"{onset}_{arm}"
                begin = now()
                e.course("level")
                e.restart((997000 if args.double else 996000) + seed, False)
                reflect.zero_()
                frames = []
                probe = arm in ("probe", "infer", "known_probe", "single")
                double = probe and args.double and arm != "single"
                response = torch.zeros((e.n, 2), device=GPU)
                for i in range(LENGTH):
                    if seed == 51:
                        frames.append(e.pos[:3].clone())
                    if i == onset:
                        e.actuator[group == 1, 2] = 0
                        e.actuator[group == 2, 5] = 0
                        if probe:
                            before = e.vel.index_select(1, v)
                            pulse = torch.zeros_like(e.last)
                            pulse[:, 2] = -0.6
                            pulse[:, 5] = -0.6
                            e.advance(pulse)
                            if double:
                                continue
                            response = before - e.vel.index_select(1, v)
                            left, right = response.unbind(1)
                            if arm in ("infer", "single"):
                                reflect[:, 0] = (right < 3) & (left > right + 2)
                            elif arm == "known_probe":
                                reflect.copy_(is_right)
                            continue
                        if arm == "known":
                            reflect.copy_(is_right)
                    if double and i == onset + 1:
                        flex = e.vel.index_select(1, v)
                        e.advance(-pulse)
                        response = e.vel.index_select(1, v) - flex
                        left, right = response.unbind(1)
                        if arm == "infer":
                            reflect[:, 0] = (right < 5) & (left > right + 2)
                        elif arm == "known_probe":
                            reflect.copy_(is_right)
                        continue
                    graph.replay()
                e.check()
                results[test_id] = (
                    torch.cat([e.outcomes(), response, reflect.float()], dim=1)
                    .cpu()
                    .numpy()
                    .reshape(SAMPLE, 3, 9)
                )
                info["checks"].append([seed, onset, arm, now() - begin])
                if frames:
                    frames.append(e.pos[:3].clone())
                    trace[test_id] = torch.stack(frames).cpu().numpy()
            print(
                seed,
                onset,
                [
                    (arm, results[f"{onset}_{arm}"][:, :, 4].mean(0).round(3).tolist())
                    for arm in arms
                ],
                flush=True,
            )
        np.savez(args.out / f"{seed}.npz", **results)
    np.savez(args.out / "trace.npz", **trace)
    info["total"] = now() - t
    (args.out / "time.json").write_text(json.dumps(info) + "\n")


if __name__ == "__main__":
    main()
