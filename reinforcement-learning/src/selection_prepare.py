"""Prepare independent landers, choose their notes, then train on a new task."""

import argparse
from pathlib import Path

import torch

import relay_fuse
import relay_ppo
import selection_lessons
import selection_pick
from selection_replay import (
    CHECKS,
    GPU,
    HISTORIES,
    ROOT,
    STEPS,
    back,
    clock,
    digest,
    distill,
    dream,
    forward,
    init,
    load,
    output,
    pulse_loss,
    read,
    reset_head,
    rng,
    save,
    shared,
    slice_net,
    stack,
    tagged,
)


def prior(folder, seed, budget):
    if (folder / "ppo.json").exists():
        assert read(folder / "ppo.json")["actions"] == budget
        return
    actor, critic = back.initial("scratch", seed, GPU)
    actor.load_state_dict(load(folder / "combined.safetensors"))
    pilot = back.Pilot(actor, critic, seed, GPU)
    world = back.ll.Lander(1100 + seed, back.ll.TRAIN_ENVS)
    history = []
    elapsed = 0.0
    try:
        for step in range(0, budget, back.BATCH):
            tick = clock()
            batch = pilot.rollout(world)
            pilot.update(batch, step)
            elapsed += clock() - tick
            if (step + back.BATCH) % back.STRIDE == 0:
                sha = save(
                    folder / f"lander-{step + back.BATCH}.safetensors",
                    actor.state_dict(),
                )
                history.append(
                    {"actions": step + back.BATCH, "sha": sha, "seconds": elapsed}
                )
    finally:
        for env in world.items:
            env.close()
    back.write(
        folder / "ppo.json",
        {"seed": seed, "actions": budget, "seconds": elapsed, "curve": history},
    )
    print("New lander", seed, budget, round(elapsed, 3), "seconds", flush=True)


def schools(out, seeds):
    selection_lessons.run(out / "prep", seeds)
    directory = out / "prep" / "independent"
    if not (directory / "run.json").exists():
        # Uses only the actor dimensions from the saved plan. Neither skills
        # nor an affine mapping are transferred into a scratch policy.
        relay_ppo.run(
            directory,
            ROOT / "relay/precision/wiring.json",
            list(seeds),
            ["scratch"],
            relay_ppo.BUDGET,
            GPU,
            radius=0.10,
        )
    assert read(directory / "run.json")["seeds"] == list(seeds)


def pick(out, seeds, actions):
    for seed in seeds:
        folder = out / "prep" / str(seed)
        prior(folder, seed, actions)
        teacher = folder / f"lander-{actions}.safetensors"
        for source in ("real", "synthetic"):
            selection_pick.choose(
                out / "confirm" / str(seed),
                seed,
                source,
                teacher,
                full=source == "synthetic",
            )


def transfer(out, seeds, actions):
    # All notes are on disk before a lander is exposed to any flight inputs.
    for seed in seeds:
        for source in ("real", "synthetic"):
            assert (out / "confirm" / str(seed) / f"{source}.json").is_file()
    folder = out / "prep"
    if (folder / "transfer.json").exists():
        assert read(folder / "transfer.json")["seeds"] == list(seeds)
        return
    teachers = load(folder / "independent/final.safetensors")
    old, random, other = [], [], []
    for seed in seeds:
        old.append(shared(load(folder / str(seed) / f"lander-{actions}.safetensors")))
        random.append(shared(back.initial("scratch", seed, GPU)[0].state_dict()))
        other.append(shared(back.initial("scratch", seed + 10000, GPU)[0].state_dict()))
    # Distill a third, independently initialized copy. Replay uses this same
    # flight target for everyone, avoiding self-targets in either comparison arm.
    n = len(seeds)
    net = distill.trainable(stack(old + random + other))
    tiny = distill.trainable(
        relay_fuse.stack([relay_fuse.fresh(s, (6, 6)) for s in seeds], GPU)
    )
    opt = torch.optim.Adam([*net.values(), *tiny.values()], lr=0.002, fused=True)
    gen = rng(9300999)
    tick = clock()
    for i in range(STEPS):
        x, _ = dream(n, gen, GPU)
        answer = forward(teachers, x)
        z = output(net, tagged(x, True).repeat(3, 1, 1))[..., 4]
        loss = (
            pulse_loss(z, answer.repeat(3, 1)).mean(1).sum()
            + pulse_loss(forward(tiny, x), answer).mean(1).sum()
        )
        opt.param_groups[0]["lr"] = 0.002 * (1 - 0.92 * i / STEPS)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    elapsed = clock() - tick
    small = save(folder / "tiny.safetensors", tiny)
    for i, s in enumerate(seeds):
        sub = folder / str(s)
        former = slice_net(net, i)
        flight = slice_net(net, n + i)
        fresh = random[i]
        for new, orig in ((former, old[i]), (flight, fresh)):
            assert all(
                torch.equal(new[k][..., :4], orig[k][..., :4]) for k in ("w2", "b2")
            )
        starts = {
            "former": former,
            "flight": flight,
            "reset": reset_head(former, fresh),
            "fresh": fresh,
        }
        sha = save(sub / "start.safetensors", stack([starts[h] for h in HISTORIES]))
        teacher_sha = save(sub / "teacher.safetensors", slice_net(net, i + 2 * n))
        back.write(
            sub / "transfer.json",
            {
                "seed": s,
                "histories": HISTORIES,
                "sha": sha,
                "teacher_sha": teacher_sha,
                "source_sha": digest(sub / f"lander-{actions}.safetensors"),
            },
        )
    back.write(
        folder / "transfer.json",
        {
            "seeds": seeds,
            "seconds": elapsed,
            "n_students": 4 * n,
            "steps": STEPS,
            "checks": CHECKS,
            "teacher_sha": digest(folder / "independent/final.safetensors"),
            "tiny_sha": small,
        },
    )
    print(
        "Flight-only distillation",
        n,
        "matched sets in",
        round(elapsed, 3),
        "seconds",
        flush=True,
    )


def run(out, phase):
    plan = read(out / "confirm/protocol.json")
    seeds = plan["seeds"]
    if phase in ("all", "schools"):
        schools(out, seeds)
    if phase in ("all", "pick"):
        pick(out, seeds, plan["landing_actions"])
    if phase in ("all", "transfer"):
        transfer(out, seeds, plan["landing_actions"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--phase", choices=["all", "schools", "pick", "transfer"], default="all"
    )
    args = p.parse_args()
    init()
    run(args.out, args.phase)
