"""Train the two original PPO drills in independent parallel replicas on CUDA."""

import torch

import lander_drills
import lander_ppo as ll
import return_drills as physics
from relay_ppo import clip_replica_gradients
from selection_replay import GPU, ROOT, back, clock, output, read, rng, save, stack

STEPS = 64
LANES = 32
UPDATES = 24
EPOCHS = 8
BATCH = STEPS * LANES


def initialize(seeds, n_actions):
    models = []
    for seed in seeds:
        torch.manual_seed(seed)
        model = ll.model(32, n_actions)
        models.append(
            {
                f"{k}{i}": (
                    layer.weight.T[None] if k == "w" else layer.bias[None, None]
                ).detach()
                for i, layer in enumerate(model[::2])
                for k in ("w", "b")
            }
        )
    return {k: w.to(GPU).requires_grad_() for k, w in stack(models).items()}


def stream(seeds, shape, offset):
    return torch.stack(
        [
            torch.rand(shape, device=GPU, generator=rng(90000000 + seed + offset))
            for seed in seeds
        ]
    )


def resets(p, draws):
    lo = torch.tensor(
        [-p["x"], p["y_min"], -p["vx"], p["vy_min"], -p["a"], -p["w"]], device=GPU
    )
    hi = torch.tensor(
        [p["x"], p["y_max"], p["vx"], p["vy_max"], p["a"], p["w"]], device=GPU
    )
    x = draws[..., :8].clone()
    x[..., :6] = lo + (hi - lo) * x[..., :6]
    contact = x[..., 6] < 0.05
    x[..., 1] = torch.where(contact, 0.001, x[..., 1])
    x[..., 6:] = contact[..., None]
    return x


@torch.no_grad()
def collect(actor, critic, mask, state, age, initial, action_draws, name, reward):
    xs, act, lp, rews, active = [], [], [], [], []
    for t in range(STEPS):
        x = state * mask
        logp = output(actor, x).log_softmax(-1)
        a = (action_draws[:, t, :, None] > logp.exp().cumsum(-1)[..., :-1]).sum(-1)
        states, r, done = physics.step(state, a, name, reward)
        age += 1
        done = done | (age >= 64)
        state = torch.where(done[..., None], initial[:, t], states)
        age = age.masked_fill(done, 0)
        xs.append(x)
        act.append(a)
        lp.append(logp.gather(-1, a[..., None]).squeeze(-1))
        rews.append(r)
        active.append(~done)
    obs = torch.stack(xs, 1).flatten(1, 2)
    val = output(critic, obs).view(len(obs), STEPS, LANES)
    last = output(critic, state * mask).squeeze(-1)
    adv = torch.empty_like(val)
    carry = torch.zeros_like(last)
    for t in reversed(range(STEPS)):
        delta = rews[t] + 0.985 * active[t] * last - val[:, t]
        carry = delta + 0.985 * 0.95 * active[t] * carry
        adv[:, t] = carry
        last = val[:, t]
    target = (val + adv).flatten(1)
    adv = adv.flatten(1)
    adv = (adv - adv.mean(1, keepdim=True)) / (adv.std(1, keepdim=True) + 1e-8)
    return (
        state,
        age,
        (
            obs,
            torch.stack(act, 1).flatten(1),
            torch.stack(lp, 1).flatten(1),
            adv,
            target,
        ),
    )


def update(actor, critic, batch, perms, opt):
    ids = torch.arange(len(batch[0]), device=GPU)[:, None]
    params = opt.param_groups[0]["params"]
    for perm in perms.unbind(1):
        for idx in perm.split(128, dim=1):
            x, a, old, adv, target = [z[ids, idx] for z in batch]
            logp = output(actor, x).log_softmax(-1)
            ratio = (logp.gather(-1, a[..., None]).squeeze(-1) - old).exp()
            pi = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
            vf = (output(critic, x).squeeze(-1) - target).square()
            loss = (pi + 0.5 * vf + 0.015 * (logp.exp() * logp).sum(-1)).mean(1).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            clip_replica_gradients(params)
            opt.step()


def lesson(seeds, name, p):
    steering = name == "steering"
    offsets = [s + (0 if steering else 300000) for s in seeds]
    actor = initialize([s + 400000 for s in offsets], 3 if steering else 2)
    critic = initialize([s + 500000 for s in offsets], 1)
    opt = torch.optim.Adam(
        [*actor.values(), *critic.values()], lr=0.002, eps=1e-5, fused=True
    )
    reward = physics.compile_reward(p)
    mask = torch.tensor([s in p["inputs"] for s in ll.OBS], device=GPU)
    draws = stream(offsets, (UPDATES * STEPS + 1, LANES, 9), 0)
    init = resets(p, draws)
    state = init[:, 0]
    age = torch.zeros(len(seeds), LANES, dtype=torch.long, device=GPU)
    perms = stream(offsets, (UPDATES, EPOCHS, BATCH), 20000).argsort(-1)
    for i in range(UPDATES):
        t = 1 + i * STEPS
        state, age, batch = collect(
            actor,
            critic,
            mask,
            state,
            age,
            init[:, t : t + STEPS],
            draws[:, t : t + STEPS, :, 8],
            name,
            reward,
        )
        opt.param_groups[0]["lr"] = 0.002 * (1 - 0.6 * i / UPDATES)
        update(actor, critic, batch, perms[:, i], opt)
    actor["w0"].detach().mul_(mask[None, :, None])
    assert all(torch.isfinite(v).all() for v in actor.values())
    return actor


def run(out, seeds):
    settings = out / "lessons.json"
    if settings.exists():
        assert read(settings)["seeds"] == list(seeds)
        return
    spec = read(ROOT / "lander/curriculum.json")["proposal"]
    parts = [[] for _ in seeds]
    times = {}
    for name in ("steering", "throttle"):
        tick = clock()
        net = lesson(seeds, name, spec[name])
        times[name] = clock() - tick
        print(name, len(seeds), "policies", times[name], flush=True)
        for j, seed in enumerate(seeds):
            state = {
                f"{2 * i}.{var}": net[f"{key}{i}"][j].T
                if key == "w"
                else net[f"{key}{i}"][j, 0]
                for i in range(3)
                for key, var in (("w", "weight"), ("b", "bias"))
            }
            save(out / str(seed) / f"{name}.safetensors", state)
            piece = ll.model(32, 3 if name == "steering" else 2).to(GPU)
            piece.load_state_dict(state)
            parts[j].append((piece, spec[name]))
    for seed, pair in zip(seeds, parts, strict=True):
        actor = lander_drills.fuse(ll.model(64, 4).to(GPU), pair)
        save(out / str(seed) / "combined.safetensors", actor.state_dict())
    back.write(
        settings,
        {
            "seeds": seeds,
            "actions_each": BATCH * UPDATES,
            "learning_s": times,
            "device": torch.cuda.get_device_name(),
        },
    )
