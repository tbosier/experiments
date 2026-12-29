"""Real LunarLander-v3. One serial Box2D driver. Inference and learning require CUDA."""

import argparse
import time
from pathlib import Path

import design as d
import effects
import numpy as np
import torch
from safetensors.torch import load_file, save_file

import lander_ppo as ll
import lander_return as back

DEV = torch.device("cuda")


class Observed(ll.Lander):
    # Keep the actual outcome of the sampled control, including terminal
    # observations before automatic reset. No extra environment calls.
    def step(self, a):
        rewards = np.empty(len(a), np.float32)
        done = np.zeros(len(a), bool)
        timeout = {}
        out = np.empty_like(self.obs)
        for i, (env, act) in enumerate(zip(self.items, a, strict=True)):
            x, r, terminal, truncated, _ = env.step(int(act))
            out[i] = x
            done[i] = terminal or truncated
            rewards[i] = r * 0.03
            if truncated and not terminal:
                timeout[i] = x
            self.obs[i] = self.reset(i) if done[i] else x
        self.results.append(out)
        return rewards, done, timeout


def elapsed():
    torch.cuda.synchronize()
    return time.perf_counter()


def resume(folder, seed, arm):
    path = folder / "result.json"
    if not path.exists():
        return False
    meta = d.read(path)
    assert meta["seed"] == seed and meta["arm"] == arm
    for file, h in meta["files"].items():
        assert d.sha(folder / file) == h
    return True


def run(root, worlds, seed, arm):
    folder = root / str(seed) / arm
    folder.mkdir(exist_ok=True, parents=True)
    if resume(folder, seed, arm):
        return
    causal = arm.split("_")[-1] == "effect"
    base = arm.split("_")[0] if "_" in arm else "scratch"
    t = elapsed()
    actor, critic = back.initial("scratch", seed, DEV)
    if base != "scratch":
        origin = folder.parent / ("drill_" + base) / "combined.safetensors"
        actor.load_state_dict(load_file(origin, device="cuda"))
    else:
        origin = d.ROOT.parent / "return" / f"scratch-{seed}" / "actor-0.safetensors"
        saved = load_file(origin, device="cuda")
        assert all(torch.equal(v, saved[k]) for k, v in actor.state_dict().items())
    agent = back.Pilot(actor, critic, seed, DEV)
    setup = elapsed() - t
    checks = []
    fits = []
    files = {}
    world = None
    train = validate = rollout = 0.0
    for n in range(d.CAP + 1):
        if n % d.CHECK == 0:
            t = elapsed()
            first = back.evaluate(actor, worlds, back.VAL, DEV)
            second = (
                back.evaluate(actor, worlds, back.CONFIRM, DEV)
                if back.qualify(first)
                else None
            )
            validate += elapsed() - t
            passed = second is not None and back.qualify(second)
            file = f"actor-{n}.safetensors"
            save_file(actor.state_dict(), folder / file)
            files[file] = d.sha(folder / file)
            checks.append(
                {
                    "updates": n,
                    "train_s": train,
                    "rollout_s": rollout,
                    "check_s": validate,
                    "pass": passed,
                    "val": first.tolist(),
                    "confirm": None if second is None else second.tolist(),
                    "file": file,
                }
            )
            print(
                seed,
                arm,
                n,
                round(float(first[:, 0].mean()), 1),
                round(train, 3),
                passed,
                flush=True,
            )
            if passed or n == d.CAP:
                break
        if world is None:
            world = Observed(seed + 1100, ll.TRAIN_ENVS)
        t = elapsed()
        world.results = []
        batch = agent.rollout(world)
        after = (
            torch.as_tensor(np.concatenate(world.results), device=DEV)
            if causal
            else None
        )
        rollout += elapsed() - t
        if causal:
            fits.append(effects.optimize(agent, batch, n * d.BLOCK, after, True))
        else:
            agent.update(batch, n * d.BLOCK)
        train += elapsed() - t
    if world is not None:
        for env in world.items:
            env.close()
    if fits:
        effect = torch.stack(fits).contiguous()
        assert torch.isfinite(effect).all()
        save_file({"effect": effect}, folder / "effects.safetensors")
        files["effects.safetensors"] = d.sha(folder / "effects.safetensors")
    actor.load_state_dict(load_file(folder / checks[-1]["file"], device="cuda"))
    test = back.evaluate(actor, worlds, back.TEST, DEV)
    save_file(critic.state_dict(), folder / "critic.safetensors")
    files["critic.safetensors"] = d.sha(folder / "critic.safetensors")
    d.write(
        folder / "result.json",
        {
            "seed": seed,
            "arm": arm,
            "source": d.sha(origin),
            "setup_s": setup,
            "curve": checks,
            "test": test.tolist(),
            "files": files,
        },
    )


def main(root, phase):
    import Box2D
    import gymnasium

    ll.configure()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    root.mkdir(exist_ok=True, parents=True)
    meta = {
        "box2d": Box2D.__version__,
        "gym": gymnasium.__version__,
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(),
        "val": back.VAL,
        "confirm": back.CONFIRM,
        "test": back.TEST,
    }
    setup = root / "env.json"
    if setup.exists():
        assert d.read(setup) == meta
    else:
        d.write(setup, meta)
    worlds = ll.envs(25)
    actor, critic = back.initial("scratch", 50, DEV)
    back.Pilot(actor, critic, 50, DEV)
    # Trigger CUDA library setup for the small linear systems before timing.
    x = torch.randn(d.BLOCK, 8, device=DEV)
    effects.contrasts(
        x,
        torch.arange(d.BLOCK, device=DEV) % 4,
        actor(x).softmax(1),
        x[:, 3],
        x + 0.001,
    )
    for i, seed in enumerate(d.SEEDS):
        if phase in ("scratch", "all"):
            run(root, worlds, seed, "effect")
        if phase in ("lessons", "all"):
            for name in d.LEARNERS:
                folder = root / str(seed) / ("drill_" + name)
                actor.load_state_dict(
                    load_file(folder / "half.safetensors", device="cuda")
                )
                dest = folder / "half-test.json"
                if not dest.exists():
                    d.write(dest, back.evaluate(actor, worlds, back.TEST, DEV).tolist())
            arms = list(d.ARMS[2:])
            for j in range(4):
                arm = arms[(i + j) % 4]
                # If both training procedures would stop before the first
                # update, the starting policy and its greedy results coincide.
                partner = (
                    arm.split("_")[0]
                    + "_"
                    + ("plain" if arm.endswith("effect") else "effect")
                )
                alt = root / str(seed) / partner / "result.json"
                if alt.exists() and d.read(alt)["curve"][-1]["updates"] == 0:
                    continue
                run(root, worlds, seed, arm)
    for env in worlds:
        env.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase", choices=["scratch", "lessons", "all"], default="all")
    main(Path("runs/main"), cli.parse_args().phase)
