"""Can offline practice recover a forgotten pilot or protect a second skill?"""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

import lander_ppo as ll
import lander_return as back
from relay_sleep import BATCH, dream, land_loss, output, pulse_loss, tagged

MODES = ("notes", "teacher", "repair")
CHECKS = (512, 3072)


def save(path, state, device):
    save_file({k: v.contiguous() for k, v in state.items()}, path)
    result = load_file(path, device=str(device))
    assert all(torch.equal(v, result[k]) for k, v in state.items())
    return result


def notebook(teacher, seed, device):
    # A fixed set of synthetic observations and soft targets, with no simulator.
    g = torch.Generator(device=device).manual_seed(882900 + seed)
    _, x = dream(1, g, device)
    return {
        "states": x.half(),
        "logits": output(teacher, tagged(x, False))[..., :4].half(),
    }


@torch.no_grad()
def drills(flight, pilot, notes, seed, steps, device):
    """Exactly one source of landing knowledge can participate in rehearsal."""
    assert (pilot is None) != (notes is None)
    gen = torch.Generator(device=device).manual_seed(940100 + seed)
    course, land = dream(steps, gen, device)
    # Precompute the teacher labels so only the student requires gradients.
    x = tagged(course, True)
    pulses = output(flight, x.reshape(1, -1, 9))[..., 4].view(steps, BATCH)
    if notes is not None:
        y = tagged(notes["states"].float(), False).expand(steps, -1, -1)
        actions = notes["logits"].float().expand(steps, -1, -1)
    else:
        y = tagged(land, False)
        actions = output(pilot, y.reshape(1, -1, 9))[..., :4].view(steps, BATCH, 4)
    return torch.cat((x, y), 1), pulses, actions


class Replay:
    """Replay one student's fixed-size optimization step with fresh inputs."""

    def __init__(self, template, device):
        self.net = {k: torch.nn.Parameter(v.clone()) for k, v in template.items()}
        n = len(template["w0"])
        self.obs = torch.zeros(n, 2 * BATCH, 9, device=device)
        self.fly = torch.zeros(n, BATCH, device=device)
        self.land = torch.zeros(n, BATCH, 4, device=device)
        self.lr = torch.tensor(0.002, device=device)
        gpu = device.type == "cuda"
        self.opt = torch.optim.Adam(
            self.net.values(), lr=self.lr, fused=gpu, capturable=gpu
        )
        self.graph = None
        if gpu:
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                for _ in range(4):
                    self.step()
            torch.cuda.current_stream(device).wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.step()
        else:
            self.step()

    def step(self):
        self.opt.zero_grad(set_to_none=True)
        z = output(self.net, self.obs)
        loss = (
            pulse_loss(z[:, :BATCH, 4], self.fly).mean()
            + land_loss(z[:, BATCH:, :4], self.land).mean()
        )
        loss.backward()
        self.opt.step()

    @torch.no_grad()
    def restart(self, initial):
        for k, p in self.net.items():
            p.copy_(initial[k])
            for t in self.opt.state[p].values():
                t.zero_()

    def run(self, inputs, steps=CHECKS[-1], *, checks=CHECKS):
        x, flight, land = inputs
        for i in range(steps):
            self.obs.copy_(x[i])
            self.fly.copy_(flight[i])
            self.land.copy_(land[i])
            self.lr.fill_(0.002 * (1 - 0.92 * i / steps))
            if self.graph is None:
                self.step()
            else:
                self.graph.replay()
            if i + 1 in checks or i + 1 == steps:
                yield i + 1


def study(folder, engine, seed, mode, device, worlds):
    sub = folder / f"{mode}-{seed}"
    sub.mkdir(exist_ok=True)
    path = sub / "result.json"
    if path.exists():
        result = json.loads(path.read_text())
        assert result["seed"] == seed and result["method"] == mode
        for row in result["curve"]:
            assert (sub / row["file"]).stat().st_size == row["file_bytes"]
        return
    # For repair, the lander has just had 8 forced PPO updates on its return.
    # Otherwise both arms start with the same flight-only controller.
    source = "replay" if mode == "repair" else "new_only"
    base = folder / f"{source}-{seed}"
    flight = load_file(base / "actor-0.safetensors", device=str(device))
    if mode == "repair":
        initial = load_file(
            base / f"actor-{back.STRIDE}.safetensors", device=str(device)
        )
        pilot = initial
    else:
        initial = flight
        pilot = back.merge(
            load_file(
                folder / f"external-{seed}" / "actor-0.safetensors", device=str(device)
            ),
            flight,
        )
    notes = None
    notes_s = 0.0
    if mode == "notes":
        tick = back.clock(device)
        data = notebook(pilot, seed, device)
        notes_s = back.clock(device) - tick
        notes = save(sub / "notes.safetensors", data, device)
        pilot = None
    tick = back.clock(device)
    engine.restart(initial)
    examples = drills(flight, pilot, notes, seed, CHECKS[-1], device)
    elapsed = 0.0
    curve = []
    for count in engine.run(examples):
        elapsed += back.clock(device) - tick
        filename = f"sleep-{count}.safetensors"
        restored = save(
            sub / filename, {k: v.detach() for k, v in engine.net.items()}, device
        )
        actor = ll.model(64, 4).to(device)
        actor.load_state_dict(back.projected(restored))
        scores = back.evaluate(
            actor, worlds, back.VAL + back.CONFIRM + back.TEST, device
        )
        v = len(back.VAL)
        c = v + len(back.CONFIRM)
        row = {
            "steps": count,
            "sleep_s": elapsed,
            "file": filename,
            "file_bytes": (sub / filename).stat().st_size,
            "weight_bytes": sum(w.nbytes for w in restored.values()),
            "pass": back.qualify(scores[:v]) and back.qualify(scores[v:c]),
            "val": scores[:v].tolist(),
            "confirm": scores[v:c].tolist(),
            "test": scores[c:].tolist(),
        }
        curve.append(row)
        print(
            mode,
            seed,
            count,
            round(elapsed, 3),
            round(scores[c:, 0].mean(), 2),
            row["pass"],
            flush=True,
        )
        tick = back.clock(device)
    back.write(
        path,
        {
            "method": mode,
            "seed": seed,
            "notes_s": notes_s,
            "notes_bytes": sum(v.nbytes for v in notes.values()) if notes else 0,
            "curve": curve,
        },
    )


def run(folder, seeds, device):
    ll.configure()
    worlds = ll.envs(25)
    tick = back.clock(device)
    engine = Replay(back.memory("new_only", seeds[0], device), device)
    setup = back.clock(device) - tick
    config = folder / "offline.json"
    if not config.exists():
        back.write(
            config,
            {
                "setup_s": setup,
                "checks": CHECKS,
                "batch": BATCH,
                "modes": MODES,
                "device": str(device),
            },
        )
    for i, seed in enumerate(seeds):
        for mode in MODES[i % 3 :] + MODES[: i % 3]:
            study(folder, engine, seed, mode, device, worlds)
    for env in worlds:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=back.SEEDS)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    run(args.folder, args.seeds, torch.device(args.device))
