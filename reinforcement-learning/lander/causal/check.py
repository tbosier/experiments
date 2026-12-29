"""CUDA checks for the intervention estimator and saved specialist policies."""

import argparse
from pathlib import Path

import design as d
import effects
import landing
import numpy as np
import torch
from safetensors.torch import load_file

import childhood as c
import lander_ppo as ll
import lander_return as back
import return_drills as sim


def estimator():
    # State-dependent treatment rates. A bare regression on action names
    # would confound engine response with drift due to the incoming state.
    torch.manual_seed(187)
    x = torch.rand(8192, 8, device="cuda")
    x[:, 1] += 0.1
    x[:, 4] -= 0.5
    x[:, 6:] = 0.0
    omega = torch.tensor(
        [[0.0, 0.0, 0.0], [-0.01, 0.0, 0.04], [0.0, 0.05, 0.0], [0.01, 0.0, -0.04]],
        device="cuda",
    )
    p = (3 * x[:, :4]).softmax(1)
    command = torch.multinomial(p, 1).flatten()
    y = x.clone()
    y[:, [2, 3, 5]] += omega[command] + 0.1 * x[:, :3]
    advantage = y[:, 5] - y[:, 3]
    q, fitted = effects.contrasts(x, command, p, advantage, y)
    # With nonlinear propensities the conditional mean need not be in
    # the baseline span. Allow sampling error in that misspecified case.
    assert (fitted - omega[None, 1:]).abs().max().item() < 0.001
    # The linear design below is exact apart from ridge shrinkage.
    diff = (x[:, :2] - 0.5) * 0.25
    linear = 0.25 + torch.cat([diff, -diff], 1)
    chosen = torch.multinomial(linear, 1).flatten()
    paired = x.clone()
    paired[:, [2, 3, 5]] += omega[chosen] + 0.1 * x[:, :3]
    _, fitted = effects.contrasts(x, chosen, linear, advantage, paired)
    torch.testing.assert_close(
        fitted, omega[None, 1:].expand_as(fitted), rtol=0.001, atol=5e-5
    )
    assert (q * p).sum(1).abs().max().item() < 1e-6
    # A held-out lane's own decisions cannot affect its fitted scores.
    alternate = command.clone()
    alternate[::2] = 0
    check, _ = effects.contrasts(x, alternate, p, advantage, y)
    torch.testing.assert_close(q[::2], check[::2])
    # At the behavior policy, the expected first derivative of the
    # clipped decomposition must equal ordinary PPO's derivative.
    logits = torch.randn(32, 4, device="cuda", requires_grad=True)
    logs = logits.log_softmax(1)
    prob = logs.detach().exp()
    predictions = torch.randn_like(logits)
    scores = torch.randn_like(logits)
    gradients = []
    for adjust in (None, predictions):
        obj = 0.0
        for k in range(4):
            # Evaluate one action at a time before weighting by propensity.
            ratio = (logs[:, k] - logs[:, k].detach()).exp()
            value = scores[:, k] if adjust is None else scores[:, k] - adjust[:, k]
            term = effects.clipped(ratio, value)
            if adjust is not None:
                term += (prob * effects.clipped(logs.exp() / prob, adjust)).sum(1)
            obj += (prob[:, k] * term).mean()
        gradients.append(torch.autograd.grad(obj, logits, retain_graph=True)[0])
    torch.testing.assert_close(*gradients, rtol=1.0e-4, atol=1.0e-7)
    print("Known engine effects, fold isolation and gradient identity passed")


@torch.no_grad()
def drills(root):
    for name in sim.LESSONS:
        n = 3 if name == "steering" else 2
        spec = c.PLAN[name]
        states = sim.starts(spec, "cuda", 97400 + n)
        mask = torch.tensor([k in spec["inputs"] for k in c.drill.OBS], device="cuda")
        reward = sim.compile_reward(spec)
        for seed in d.SEEDS:
            prior = None
            for method in d.LEARNERS:
                folder = root / str(seed) / ("drill_" + method)
                w = load_file(folder / (name + ".safetensors"), device="cuda")
                if prior is not None:
                    for k, v in w.items():
                        torch.testing.assert_close(v[0], prior[k][0], rtol=0, atol=0)
                prior = w
                with torch.device("cuda"):
                    actor = ll.model(32, n)
                with np.load(folder / (name + ".npz")) as saved:
                    for index in [0, 3, 6]:
                        actor.load_state_dict({k: t[index] for k, t in w.items()})
                        x = states
                        live = torch.ones(len(x), device="cuda", dtype=torch.bool)
                        score = torch.zeros(len(x), device="cuda")
                        for _ in range(c.T):
                            act = actor(x * mask).argmax(-1)
                            x, r, done = sim.step(x, act, name, reward)
                            score += r * live
                            live = live & ~done
                        np.testing.assert_allclose(
                            score.cpu().numpy(), saved["scores"][index], atol=1.0e-4
                        )
                for index, tag in [(3, "half"), (6, "combined")]:
                    net, _ = c.combine(folder, index)
                    saved = load_file(folder / (tag + ".safetensors"), device="cuda")
                    assert all(
                        torch.equal(t, saved[k]) for k, t in net.state_dict().items()
                    )
        print(name, "replayed on CUDA")


def selected(root):
    # This optional check requires Gymnasium's serial Box2D driver.
    worlds = ll.envs(25)
    for path in sorted(root.glob("*/*/result.json")):
        data = d.read(path)
        if "curve" not in data:
            continue
        actor = ll.model(64, 4).to("cuda")
        actor.load_state_dict(
            load_file(path.parent / data["curve"][-1]["file"], device="cuda")
        )
        values = back.evaluate(actor, worlds, back.TEST, landing.DEV)
        np.testing.assert_allclose(values, data["test"], atol=1.0e-5)
    for e in worlds:
        e.close()
    print("All new final LunarLander results reproduced")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("results"))
    cli.add_argument("--landing", action="store_true")
    args = cli.parse_args()
    ll.configure()
    estimator()
    drills(args.root)
    if args.landing:
        selected(args.root)
