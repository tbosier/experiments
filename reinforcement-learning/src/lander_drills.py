"""Interpret arithmetic lesson rewards, train specialist actors and fuse their layers."""

import ast
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

OBS = ("x", "y", "vx", "vy", "a", "w", "l", "r")
FUNCTIONS = {
    "abs": (np.abs, 1),
    "clip": (np.clip, 3),
    "max": (np.maximum, 2),
    "min": (np.minimum, 2),
}
OPS = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide}
VARIABLES = set(OBS) | {"n" + s for s in OBS[:6]} | {"side", "firing", "contact"}


def arithmetic(expr, functions=FUNCTIONS, operators=OPS):
    """Compile only the bounded element-wise arithmetic supplied in the lesson."""
    if len(expr) > 2000:
        raise ValueError("Reward expression too long")
    tree = ast.parse(expr, mode="eval")
    if len(list(ast.walk(tree))) > 512:
        raise ValueError("Too many reward operations")

    def compile_node(node):
        if isinstance(node, ast.Name) and node.id in VARIABLES:
            return lambda x: x[node.id]
        if (
            isinstance(node, ast.Constant)
            and type(node.value) in (int, float)
            and abs(node.value) < 10000
        ):
            return lambda x: float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            op = operators[type(node.op)]
            a, b = compile_node(node.left), compile_node(node.right)
            return lambda x: op(a(x), b(x))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            child = compile_node(node.operand)
            return lambda x: -child(x)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in functions
        ):
            fn, n = functions[node.func.id]
            if len(node.args) == n and not node.keywords:
                terms = [compile_node(t) for t in node.args]
                return lambda x: fn(*(term(x) for term in terms))
        raise ValueError("Unsupported reward term")

    return compile_node(tree.body)


class Lesson:
    def __init__(self, spec, steering, seed, count=32):
        self.spec = spec
        self.steering = steering
        self.rng = np.random.default_rng(seed)
        self.reward = arithmetic(spec["reward"])
        if (
            not set(spec["inputs"]) <= set(OBS)
            or not spec["inputs"]
            or not 0.05 <= spec["logit_scale"] <= 1.5
        ):
            raise ValueError("Invalid inputs or scale")
        self.mask = np.array([s in spec["inputs"] for s in OBS], dtype=np.float32)
        self.state = np.zeros((count, 8), np.float32)
        self.age = np.zeros(count, int)
        self.reset(np.ones(count, bool))
        self.obs = self.state * self.mask

    def reset(self, selected):
        size = selected.sum()
        if size == 0:
            return
        p = self.spec
        if not (
            0.02 <= p["y_min"] <= p["y_max"] <= 1.5
            and -1.2 <= p["vy_min"] <= p["vy_max"] <= 1
            and all(0 <= p[k] <= 1.5 for k in ("x", "vx", "a", "w"))
        ):
            raise ValueError("Lesson reset range invalid")
        lo = [-p["x"], p["y_min"], -p["vx"], p["vy_min"], -p["a"], -p["w"]]
        hi = [p["x"], p["y_max"], p["vx"], p["vy_max"], p["a"], p["w"]]
        rows = np.zeros((size, 8), np.float32)
        rows[:, :6] = self.rng.uniform(lo, hi, size=(size, 6))
        landed = self.rng.random(size) < 0.05
        rows[landed, 1] = 0.001
        rows[landed, 6:] = 1
        self.state[selected] = rows
        self.age[selected] = 0

    def step(self, action):
        x, y, vx, vy, a, w, _, _ = self.state.T
        firing = (action != 0).astype(np.float32)
        side = np.zeros_like(x)
        if self.steering:
            side = (action == 1).astype(np.float32) - (action == 2).astype(np.float32)
            nw = w + 0.04 * side
            na = a + 0.05 * nw
            nvx = vx - 0.037 * a - 0.01 * side
            nx = x + 0.01 * nvx
            nvy = vy
        else:
            nx, nvx, na, nw = x, vx, a, w
            nvy = vy - 0.026 + 0.047 * firing
        ny = y + 0.0225 * nvy
        contact = ny <= 0
        next_state = np.stack([nx, ny, nvx, nvy, na, nw], axis=1)
        values = dict(zip(OBS, self.state.T, strict=True))
        values.update({"n" + key: next_state[:, i] for i, key in enumerate(OBS[:6])})
        values.update(contact=contact.astype(np.float32), side=side, firing=firing)
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            reward = self.reward(values)
        if not np.isfinite(reward).all():
            raise ValueError("Non-finite lesson reward")
        self.age += 1
        terminal = contact | (self.age >= 64)
        self.state[:, :6] = next_state
        self.reset(terminal)
        self.obs = self.state * self.mask
        return np.clip(reward, -10, 10), terminal, {}


@torch.no_grad()
def fuse(actor, parts):
    for p in actor.parameters():
        p.zero_()
    for i, (piece, spec) in enumerate(parts):
        group = slice(i * 32, (i + 1) * 32)
        actor[0].weight[group] = piece[0].weight
        actor[0].bias[group] = piece[0].bias
        actor[2].weight[group, group] = piece[2].weight
        actor[2].bias[group] = piece[2].bias
        for target, source in [(1, 1), (3, 2)] if i == 0 else [(2, 1)]:
            actor[4].weight[target, group] = spec["logit_scale"] * (
                piece[4].weight[source] - piece[4].weight[0]
            )
            actor[4].bias[target] = spec["logit_scale"] * (
                piece[4].bias[source] - piece[4].bias[0]
            )
    return actor


def teach(seed, out, model, ppo):
    curriculum = json.loads(
        (Path(__file__).resolve().parent.parent / "lander/curriculum.json").read_text()
    )["proposal"]
    parts = []
    torch.manual_seed(37191 + seed)
    for i, name in enumerate(("steering", "throttle")):
        spec = curriculum[name]
        offset = seed + 7000 * i
        lesson = Lesson(spec, i == 0, offset)
        actor = model(32, 3 - i)
        trainer = ppo(actor, model(32, 1), offset + 41103)
        for step in range(24):
            batch = trainer.rollout(lesson, 64, 0.985, 0.95)
            trainer.train(
                batch, 0.002 * (1 - 0.6 * step / 24), entropy=0.015, epochs=8, size=128
            )
        with torch.no_grad():
            actor[0].weight.mul_(torch.from_numpy(lesson.mask))
        save_file(actor.state_dict(), out / f"{name}.safetensors")
        parts.append((actor, spec))
    result = fuse(model(64, 4), parts)
    save_file(result.state_dict(), out / "combined.safetensors")
    return result
