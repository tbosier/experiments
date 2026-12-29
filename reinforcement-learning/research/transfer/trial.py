"""GPU dispenser decisions. See README for the observation and accounting contract."""

import argparse
import csv
import json
import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn

DEV = "cuda"
B = 1024
FEE = 0.14
PRIOR = 32
CAP = 128
MODES = ["ppo", "branch", "independent"]
FAMILIES = ["lesson", "arrival", "new", "replaced"]


def cases(u, family):
    # Calibrated sensor belief, gap, physical tail, paint, level error and nuisance.
    sign = (u[:, 0] < 0.5).float() * 2 - 1
    tier = (u[:, 1] * 4).floor()
    gap = (u[:, 2] * 4).floor()
    if family == "lesson":
        g = 4 + 4 * gap + 4 * (gap >= 2)
        weak = 0.20
        color = 0.75
    elif family == "arrival":
        g = 3 + 4 * gap + 3 * (gap >= 2)
        weak = 0.25
        color = 0.25
    elif family == "new":
        g = 2 + 6 * gap
        weak = 0.30
        color = 0.5
    else:
        g = 3 + 4 * gap + 3 * (gap >= 2)
        weak = 0.25
        color = 0.25
    rare = (tier == 1) * 0.04 + (tier == 2) * weak + (tier == 3) * 0.5
    signal = sign * (1 - 2 * rare)
    paint = sign * ((u[:, 3] < color).float() * 2 - 1)
    x = torch.stack(
        (
            signal,
            (g - 10) / 10,
            paint,
            u[:, 4] * 2 - 1,
            u[:, 5] * 2 - 1,
            u[:, 6] * 2 - 1,
        ),
        1,
    )
    return x, g


def simulate(x, gap, noise, family):
    # Each macro-action makes its own final stop. Measurement noise <= 0.9 mL.
    p = (1 + x[:, 0]) * 0.5
    if family == "replaced":
        p = 1 - p
    tail = gap * (noise[:, 0] < p)
    probe = (noise[:, 1] * 2 - 1) * 0.9
    read = (noise[:, 2] * 2 - 1) * 0.9
    # Tail is 5+tail. The four compensations below omit the common 5.
    choices = torch.stack((gap * 0, gap * 0.5, gap, tail + probe), 1)
    err = tail[:, None] - choices + read[:, None]
    ok = (err.abs() <= 5).float()
    return ok, err


def stat(a, ok, err):
    passed = ok.gather(1, a[:, None]).flatten()
    e = err.gather(1, a[:, None]).flatten()
    check = (a == 3).float()
    return torch.stack(
        (
            passed,
            check,
            passed * (1 - check),
            (e > 5).float(),
            (e > 50).float(),
            passed - FEE * check,
            e.abs(),
        ),
        1,
    ).mean(0)


def assessment(seed, family, n):
    gen = torch.Generator(DEV).manual_seed(seed)
    z = torch.rand(n, 10, device=DEV, generator=gen)
    x, g = cases(z, family)
    ok, err = simulate(x, g, z[:, 7:], family)
    return x, ok, err


def controls(batch):
    x, ok, err = batch
    high = (x[:, 0] > 0).long() * 2
    direct = torch.where(x[:, 1] < 0, 1, high)
    risk = (1 - x[:, 0].abs()) * 0.5
    acts = {
        "always": high * 0 + 3,
        "never": direct,
        "fixed": high * 0 + 1,
        "information": torch.where(risk > FEE, 3, direct),
        "rule": torch.where((risk > FEE) & (x[:, 1] > 0), 3, direct),
    }
    return {k: stat(a, ok, err) for k, a in acts.items()}


def net():
    return nn.Sequential(
        nn.Linear(6, 48), nn.Tanh(), nn.Linear(48, 48), nn.Tanh(), nn.Linear(48, 5)
    ).to(DEV)


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


class Run:
    def __init__(self):
        self.policy = net()
        self.opt = torch.optim.Adam(
            self.policy.parameters(), lr=0.0035, eps=1.0e-5, fused=True, capturable=True
        )
        self.graphs = {}
        self.actions = torch.arange(4, device=DEV).repeat(B // 4)
        self.cost = torch.tensor([0.0, 0.0, 0.0, FEE], device=DEV)
        self.noise = torch.empty(B, 14, device=DEV).uniform_()
        self.rng = torch.Generator(DEV)
        for family in ("lesson", "arrival"):
            for mode in MODES:
                for _ in range(3):
                    self.update(mode, family)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                    self.update(mode, family)
                self.graphs[family, mode] = g

    def reset(self, seed, prior=None):
        torch.manual_seed(713812 + seed)
        init = net() if prior is None else prior
        self.policy.load_state_dict(init.state_dict() if prior is None else prior)
        for s in self.opt.state.values():
            for t in s.values():
                t.zero_()

    def update(self, mode, family):
        z = self.noise
        with torch.no_grad():
            independent = mode == "independent"
            if mode != "ppo":
                x, g = cases(z[: B // 4], family)
                x = x.repeat_interleave(4, 0)
                g = g.repeat_interleave(4, 0)
                eps = (
                    z[:, 7:10]
                    if independent
                    else z[: B // 4, 7:10].repeat_interleave(4, 0)
                )
            else:
                x, g = cases(z, family)
                eps = z[:, 7:10]
            old = self.policy(x)
            logp = old[:, :4].log_softmax(1)
            logp.exp()
            if mode == "ppo":
                noise = -(-z[:, 10:14].clamp(1.0e-6, 1 - 1.0e-6).log()).log()
                a = (logp + noise).argmax(1)
            else:
                a = self.actions
            ok, _ = simulate(x, g, eps, family)
            reward = (ok - self.cost).gather(1, a[:, None]).flatten()
            before = logp.gather(1, a[:, None]).flatten()
            if mode == "ppo":
                weights = torch.ones_like(reward)
                target = reward
            else:
                # Enumerated action expectation, with or without common random numbers.
                weights = 4 * before.exp()
                target = (reward * weights).view(-1, 4).mean(1).repeat_interleave(4)
            adv = reward - (old[:, 4] if mode == "ppo" else target)
            adv = adv / adv.square().mean().sqrt().clamp_min(0.08)
        for _ in range(3):
            out = self.policy(x)
            lp = out[:, :4].log_softmax(1)
            ratio = (lp.gather(1, a[:, None]).flatten() - before).exp()
            gain = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
            loss = (
                -(weights * gain).mean()
                + 0.3 * (out[:, 4] - target).square().mean()
                + 0.01 * (lp.exp() * lp).sum(1).mean()
            )
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), 1)
            self.opt.step()

    def train(self, mode, family, k):
        replay = self.graphs[family, mode].replay
        t = sync()
        for _ in range(k):
            self.noise.uniform_(generator=self.rng)
            replay()
        return sync() - t

    @torch.no_grad()
    def score(self, batch):
        x, ok, err = batch
        return stat(self.policy(x)[:, :4].argmax(1), ok, err)

    def snapshot(self):
        return {k: v.detach().clone() for k, v in self.policy.state_dict().items()}


FIELDS = [
    "success",
    "checks",
    "no_probe_success",
    "over_target",
    "overflow",
    "utility",
    "mae",
]


def row(tag, seed, family, vals):
    return dict(
        seed=seed,
        method=tag,
        world=family,
        **dict(zip(FIELDS, vals.tolist(), strict=True)),
    )


def write(path, data):
    with path.open("w", newline="") as f:
        csvout = csv.DictWriter(f, fieldnames=data[0].keys(), lineterminator="\n")
        csvout.writeheader()
        csvout.writerows(data)


def main(d, dev):
    d.mkdir(parents=True)
    t0 = sync()
    run = Run()
    seeds = list(range(21, 24) if dev else range(110, 122))
    system = {
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "seeds": seeds,
        "setup_s": sync() - t0,
        "actor_with_value_bytes": sum(
            t.numel() * t.element_size() for t in run.policy.parameters()
        ),
        "decisions_per_update": B,
        "prior_updates": PRIOR,
        "max_updates": CAP,
    }
    curves = []
    times = []
    exams = []
    records = {}
    print(system)
    for seed in seeds:
        val = assessment(470000 + seed, "arrival", 256)
        exams0 = {
            f: assessment(190000 + seed * 10 + i, f, 512)
            for i, f in enumerate(FAMILIES)
        }
        for f, batch in exams0.items():
            for k, v in controls(batch).items():
                exams.append(row(k, seed, f, v))
        lessons = {"none": (None, 0.0)}
        for mode in MODES:
            run.reset(seed)
            run.rng.manual_seed(135000 + seed)
            ts = run.train(mode, "lesson", PRIOR)
            lessons[mode] = (run.snapshot(), ts)
            for k, v in lessons[mode][0].items():
                records[f"{seed}.base.{mode}.{k}"] = v
        arms = [
            ("none", "ppo"),
            ("none", "branch"),
            ("none", "independent"),
            ("ppo", "ppo"),
            ("branch", "branch"),
            ("independent", "independent"),
            ("ppo", "branch"),
            ("branch", "ppo"),
        ]
        for j in range(len(arms)):
            pre, how = arms[(j + seed) % len(arms)]
            tag = pre + "+" + how
            prior, prep = lessons[pre]
            run.reset(seed, prior)
            run.rng.manual_seed(24000 + seed)
            found = False
            elapsed = 0
            checks = 0
            for k in range(0, CAP + 1, 4):
                if k:
                    elapsed += run.train(how, "arrival", 4)
                t = sync()
                vals = run.score(val)
                checks += sync() - t
                curves.append(
                    dict(
                        seed=seed,
                        method=tag,
                        k=k,
                        seconds=elapsed,
                        validation_s=checks,
                        **dict(zip(FIELDS, vals.tolist(), strict=True)),
                    )
                )
                if k in (0, CAP):
                    exams.append(
                        row(
                            tag, seed, "arrival_" + str(k), run.score(exams0["arrival"])
                        )
                    )
                hit = vals[0].item() >= 0.95 and vals[1].item() <= 0.35
                if not found and (hit or k == CAP):
                    found = True
                    for f, b in exams0.items():
                        exams.append(row(tag, seed, f, run.score(b)))
                    t = PRIOR if prior is not None else 0
                    times.append(
                        {
                            "seed": seed,
                            "method": tag,
                            "qualified": int(hit),
                            "updates": k,
                            "prior": t,
                            "total_updates": k + t,
                            "actions": k * B,
                            "total_actions": (k + t) * B,
                            "seconds": elapsed,
                            "prior_s": prep,
                            "total_s": elapsed + prep,
                            "validation_s": checks,
                        }
                    )
                    for key, v in run.snapshot().items():
                        records[f"{seed}.{tag}.{key}"] = v
        print(
            seed,
            [(r["method"], r["updates"], r["qualified"]) for r in times[-len(arms) :]],
            flush=True,
        )
    system.update(elapsed_s=sync() - t0, peak_bytes=torch.cuda.max_memory_allocated())
    save_file(records, d / "models.safetensors")
    system["file_bytes"] = (d / "models.safetensors").stat().st_size
    write(d / "trials.csv", times)
    write(d / "curves.csv", curves)
    write(d / "test.csv", exams)
    (d / "system.json").write_text(json.dumps(system, indent=2) + "\n")
    print(system)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dev", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        main(a.out, a.dev)
