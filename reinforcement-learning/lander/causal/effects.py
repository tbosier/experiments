"""GPU implementation of a cross-fitted action-effect control variate for PPO."""

import torch
import torch.nn.functional as F


def coefficient(x, y, penalty):
    # Fit the two independent environment folds in one batched CUDA call.
    xt = x.transpose(1, 2)
    matrix = xt @ x + penalty * torch.eye(x.size(2), device=x.device)
    return torch.linalg.solve_ex(matrix, xt @ y)[0]


@torch.no_grad()
def contrasts(x, action, prob, adv, next_x):
    # Adjacent lanes go in different folds at every time step.
    def split(t):
        return t.reshape(-1, 2, t.shape[-1]).transpose(0, 1)

    def other(t):
        return t.flip(0)

    p = split(prob)
    state = split(x)
    delta = split(next_x - x)[:, :, [2, 3, 5]]
    condition = (
        (state[:, :, 1:2] > 0.08)
        & (state[:, :, 4:5].abs() < 0.65)
        & (state[:, :, 6:8].sum(-1, keepdim=True) == 0)
    )
    mask = condition.float()
    treatment = split(F.one_hot(action, prob.size(1)).float()) - p
    bias = torch.ones_like(state[:, :, :1])
    # A small baseline absorbs gravity and ordinary drift. The randomized
    # action residual identifies an average contrast against coasting.
    history = torch.cat([bias, state[:, :, :6]], -1)
    design = torch.cat([history, treatment[:, :, 1:]], -1)
    response = coefficient(design * mask, delta * mask, 0.025)
    engine = response[:, history.size(2) :]
    coasting = torch.zeros_like(engine[:, :1])
    doses = torch.cat([coasting, engine], 1)
    # A smooth basis for the signed response and the size of an impulse.
    scale = doses.norm(dim=-1, keepdim=True).amax(1, keepdim=True).clamp_min(0.001)
    doses = doses / scale
    doses = torch.cat([doses, doses.norm(dim=-1, keepdim=True)], 2)
    features = torch.cat([bias, state, state[:, :, :6].abs()], -1)
    observed = treatment @ doses
    regressors = (features.unsqueeze(-1) * observed.unsqueeze(-2)).flatten(2)
    slopes = coefficient(regressors, split(adv[:, None]), 6.0)
    # Every prediction uses the opposite fold's physical and return fits.
    values = (features @ other(slopes).reshape(2, features.size(2), 4)) @ other(
        doses
    ).transpose(1, 2)
    values = values.clamp(-2.0, 2.0)
    centered = values - (p * values).sum(-1, keepdim=True)
    return centered.transpose(0, 1).reshape_as(prob), engine


def clipped(ratio, value):
    return torch.minimum(ratio * value, ratio.clamp(0.8, 1.2) * value)


def objective(logp, a, old, adv, adjust, prior):
    ratio = (logp.gather(1, a[:, None])[:, 0] - old).exp()
    if adjust is None:
        return -clipped(ratio, adv).mean()
    correction = adjust.gather(1, a[:, None])[:, 0]
    model = clipped(logp.exp() / prior.clamp_min(1.0e-12), adjust)
    return -(clipped(ratio, adv - correction) + (prior * model).sum(1)).mean()


def optimize(pilot, batch, progress, after, causal, lesson=False):
    from lander_ppo import BUDGET

    x, act, old, adv, returns = batch
    adv = (adv - adv.mean()) / (adv.std() + 1.0e-8)
    if causal:
        with torch.no_grad():
            prior = pilot.actor(x).softmax(1)
            correction, engine = contrasts(x, act, prior, adv, after)
    else:
        prior = correction = engine = None
    if lesson:
        lr = 0.002 * (1.0 - 0.6 * progress / 24)
        epochs, size, entropy = 8, 128, 0.015
    else:
        lr = 0.0007 * (1 - 0.75 * progress / BUDGET)
        epochs, size, entropy = 6, 256, 0.006
    pilot.opt.param_groups[0]["lr"] = lr
    for _ in range(epochs):
        for idx in torch.randperm(
            len(x), device=x.device, generator=pilot.shuffle
        ).split(size):
            z = x[idx]
            logp = pilot.actor(z).log_softmax(1)
            pi = objective(
                logp,
                act[idx],
                old[idx],
                adv[idx],
                correction[idx] if causal else None,
                prior[idx] if causal else None,
            )
            v = (pilot.critic(z).squeeze(1) - returns[idx]).square().mean()
            loss = pi + 0.5 * v + entropy * (logp.exp() * logp).sum(1).mean()
            pilot.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pilot.params, 0.5)
            pilot.opt.step()
    return engine
