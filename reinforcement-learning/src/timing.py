"""Time scratch, transfer and offline replay one pilot at a time, on tight Drift Relay."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

import relay_ppo as ppo
import relay_sleep as sleep
from relay_fuse import forward, layout, read_plan, source, stack
from relay_world import VALIDATION, courses, evaluate, training_world

SEEDS = list(range(41, 53))
RADIUS = 0.10
HOLDOUT = 8753018
SNAPSHOTS = (128, 512, sleep.STEPS)
ARMS = ("scratch", "111")
STAGES = ("confirmed", "full")


def frozen(net):
    return {k: v.detach().clone() for k, v in net.items()}


def train(seed, arm, plan, device, budget=ppo.BUDGET):
    """Same PPO, worlds and qualification rule as relay_ppo. Always run to the cap."""
    now = lambda: ppo.clock(device)
    shape = layout(plan)
    start = now()
    actor, critic, opt = ppo.initial([seed], [arm], plan, device)
    world = training_world([seed], 1, ppo.LANES, budget, device, RADIUS)
    rng = ppo.paired_draws([seed], 1, budget // ppo.BATCH, device)
    val = courses(128, VALIDATION, device)
    setup = now() - start
    train_s = 0.0
    checks = []
    first = None
    for moves in range(0, budget + 1, ppo.BATCH):
        if moves % ppo.STRIDE == 0:
            avg = (
                evaluate(lambda x: forward(actor, x, shape), 1, val, RADIUS)
                .float()
                .mean()
                .item()
            )
            checks.append([moves, avg, train_s, now() - start])
            if (
                len(checks) > 1
                and min(avg, checks[-2][1]) >= ppo.TARGET
                and first is None
            ):
                first = (len(checks) - 1, frozen(actor))
            if moves == budget:
                break
        tick = now()
        draws, perms = next(rng)
        batch = ppo.rollout(actor, critic, world, draws, shape)
        ppo.update(
            actor,
            critic,
            opt,
            batch,
            perms,
            0.001 * (1 - 0.75 * moves / ppo.BUDGET),
            shape,
        )
        train_s += now() - tick
    if first is None and budget == ppo.BUDGET:
        raise RuntimeError(f"Did not qualify in {budget} moves for {arm} {seed}")
    return np.array(checks), setup, first, frozen(actor)


def consolidate(pilot, flight, shape, seed, device, steps=sleep.STEPS):
    """Train only the shared student. Freeze intermediate copies off the training clock."""
    gen = torch.Generator(device=device).manual_seed(662000 + seed)
    student = sleep.trainable(sleep.expand(pilot))
    opt = torch.optim.Adam(student.values(), lr=0.002, fused=device.type == "cuda")
    times = []
    nets = []
    elapsed = 0.0
    tick = ppo.clock(device)
    for i in range(steps):
        x, y = sleep.dream(1, gen, device)
        z = sleep.output(student, sleep.tagged(x, True))[..., 4]
        pred = sleep.output(student, sleep.tagged(y, False))[..., :4]
        loss = (
            sleep.pulse_loss(z, forward(flight, x, shape)).mean()
            + sleep.land_loss(pred, sleep.output(pilot, y)).mean()
        )
        opt.param_groups[0]["lr"] = 0.002 * (1 - 0.92 * i / sleep.STEPS)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i + 1 in SNAPSHOTS:
            elapsed += ppo.clock(device) - tick
            times.append(elapsed)
            nets.append(frozen(student))
            tick = ppo.clock(device)
    return times, nets


def run(out, device):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    out.mkdir(exist_ok=False, parents=True)
    plan = read_plan()
    shape = layout(plan)
    holdout = courses(512, HOLDOUT, device)
    meta = {
        "seeds": SEEDS,
        "arms": ARMS,
        "stages": STAGES,
        "snapshots": SNAPSHOTS,
        "batch": ppo.BATCH,
        "offline_per_task": sleep.BATCH,
        "mini": ppo.MINI,
        "epochs": ppo.EPOCHS,
        "radius": RADIUS,
        "test_seed": HOLDOUT,
        "validation": VALIDATION,
        "torch": torch.__version__,
        "hardware": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
    }
    (out / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n")

    def lander(seed):
        return stack([source(plan["full"]["skill"], seed, True)], device)

    # Pay library startup, first CUDA kernels and optimizer construction outside timing.
    for a in ARMS:
        warm = train(41, a, plan, device, ppo.STRIDE)[-1]
    consolidate(lander(41), warm, shape, 41, device, steps=16)
    for i, seed in enumerate(SEEDS):
        pilot = lander(seed)
        records = {}
        policies = {}
        for arm in ARMS[:: 1 if i % 2 == 0 else -1]:
            checks, setup, (idx, early), final = train(seed, arm, plan, device)
            records[arm + "_setup"] = setup
            records[arm + "_curve"] = checks
            records[arm + "_index"] = idx
            policies[arm] = (early, final)
            print(seed, arm, checks[idx].round(3), checks[-1].round(3), flush=True)
        for arm in ARMS:
            records[arm + "_test"] = np.stack(
                [
                    evaluate(
                        lambda x, net=net: forward(net, x, shape), 1, holdout, RADIUS
                    )[0]
                    .cpu()
                    .numpy()
                    for net in policies[arm]
                ]
            )
        for j in [0, 1] if i % 2 == 0 else [1, 0]:
            stage = STAGES[j]
            times, nets = consolidate(pilot, policies["111"][j], shape, seed, device)
            records[stage + "_sleep"] = times
            records[stage + "_test"] = np.stack(
                [
                    evaluate(
                        lambda x, net=net: sleep.output(net, sleep.tagged(x, True))[
                            ..., 4
                        ],
                        1,
                        holdout,
                        RADIUS,
                    )[0]
                    .cpu()
                    .numpy()
                    for net in nets
                ]
            )
            save_file(
                {k: torch.cat([net[k] for net in nets]) for k in nets[0]},
                out / f"{stage}-{seed}.safetensors",
            )
            print(
                seed,
                stage,
                "offline",
                np.round(times, 3),
                "beacons",
                records[stage + "_test"].mean(1).round(3),
                flush=True,
            )
        np.savez_compressed(out / f"timing-{seed}.npz", **records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    run(args.out, torch.device(args.device))
