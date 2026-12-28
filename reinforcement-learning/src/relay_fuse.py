"""Fold an offline affine wiring plan and existing policies into one actor."""

import ast
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn

from lander_ppo import model
from relay_plan import EXTRAS, FEATURES, LANDERS, NAMES, OUTPUTS, source_path

ROOT = Path(__file__).resolve().parent.parent
WIRES = ("full", "second", "third")
MASKS = tuple(f"{i:03b}" for i in range(8))
ARMS = ("scratch", "cadence", "features", "rule", *MASKS)


def affine(expr):
    """Return the 8 slopes and intercept. Only affine arithmetic is accepted."""
    if not isinstance(expr, str) or len(expr) > 192 or not expr.isascii():
        raise ValueError("Invalid input expression")
    try:
        root = ast.parse(expr, mode="eval").body
    except SyntaxError as e:
        raise ValueError("Expected one expression") from e
    if len(list(ast.walk(root))) > 80:
        raise ValueError("Too many operations")
    basis = np.eye(9)

    def parse(node):
        if isinstance(node, ast.Name) and node.id in FEATURES:
            return basis[FEATURES.index(node.id)]
        if (
            isinstance(node, ast.Constant)
            and type(node.value) in (int, float)
            and abs(node.value) <= 100
        ):
            return node.value * basis[-1]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -parse(node.operand)
        if isinstance(node, ast.BinOp):
            a, b = parse(node.left), parse(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                if not a[:-1].any():
                    return a[-1] * b
                if not b[:-1].any():
                    return b[-1] * a
        raise ValueError(f"Expected affine input, got {expr}")

    row = parse(root)
    if not (abs(row) <= 4).all():
        raise ValueError("Input coefficient too large")
    return torch.tensor(row, dtype=torch.float32)


def read_plan(path=ROOT / "relay/wiring.json"):
    data = json.loads(path.read_text())["proposal"]
    names = [data[key]["skill"] for key in WIRES]
    if (
        len(set(names)) != 3
        or names[0] not in LANDERS
        or not set(names[1:]) <= set(EXTRAS)
    ):
        raise ValueError("Need one full lander and two distinct companions")
    if data["best_single"] not in names or not -3 <= data["bias"] <= 3:
        raise ValueError("Invalid priority or pulse bias")
    for key, name in zip(WIRES, names, strict=True):
        part = data[key]
        if len(part["inputs"]) != (6 if name == "logic" else 8):
            raise ValueError("Input count does not match source")
        for expr in part["inputs"]:
            affine(expr)
        co = part["coefficients"]
        if (
            len(co) != OUTPUTS[NAMES.index(name)]
            or not any(co)
            or not all(abs(c) <= 2 for c in co)
        ):
            raise ValueError("Invalid output map")
        if len(co) > 1 and abs(sum(co)) > 1e-6:
            raise ValueError("Expected a contrast of logits")
    return data


def source(name, seed, trained):
    path = source_path(name, seed)
    torch.manual_seed(820000 + seed * 10 + NAMES.index(name))
    if name in ("logic", "alarm"):
        widths = (6, 16, 16, 1) if name == "logic" else (8, 24, 16, 1)
        if trained:
            table = load_file(path)
            index = (128 if name == "logic" else 384) + seed
            return [
                (table[f"w{i}"][index].T, table[f"b{i}"][index, 0]) for i in range(3)
            ]
        return [
            (torch.randn(b, a) * math.sqrt((2 if b > 1 else 0.25) / a), torch.zeros(b))
            for a, b in itertools.pairwise(widths)
        ]
    actor = model(64 if name in LANDERS else 32, OUTPUTS[NAMES.index(name)])
    if trained:
        actor.load_state_dict(load_file(path))
    elif name in ("throttle", "steering"):
        mask = [1, 3, 6, 7] if name == "throttle" else [0, 1, 2, 4, 5, 6, 7]
        with torch.no_grad():
            actor[0].weight[:, [i for i in range(8) if i not in mask]] = 0
    return [(actor[i].weight.detach(), actor[i].bias.detach()) for i in (0, 2, 4)]


def layout(plan):
    sizes = {
        "lander": (64, 64),
        "graduate": (64, 64),
        "steering": (32, 32),
        "throttle": (32, 32),
        "logic": (16, 16),
        "alarm": (24, 16),
    }
    return tuple(
        (sizes[plan[key]["skill"]], plan[key]["skill"] in ("logic", "alarm"))
        for key in WIRES
    )


def fresh(seed, widths, critic=False):
    torch.manual_seed((320001 if critic else 870001) + seed)
    layers = [nn.Linear(a, b) for a, b in zip([8, *widths], [*widths, 1], strict=True)]
    for i, layer in enumerate(layers):
        nn.init.orthogonal_(
            layer.weight, 2**0.5 if i < 2 else (1.0 if critic else 0.01)
        )
        nn.init.zeros_(layer.bias)
    return [(m.weight.detach(), m.bias.detach()) for m in layers]


def project(part, layers):
    rows = torch.stack([affine(e) for e in part["inputs"]])
    co = torch.tensor(part["coefficients"], dtype=torch.float32)[None]
    (w, b), hidden, (last, intercept) = layers
    return [(w @ rows[:, :8], b + w @ rows[:, 8]), hidden, (co @ last, co @ intercept)]


def assemble(seed, arm, plan):
    sizes = [sum(s[i] for s, _ in layout(plan)) for i in range(2)]
    random = fresh(seed, sizes)
    if arm == "rule":
        # Standalone threshold from the archived planner's explanation. No
        # trained weights. 16 equal paths give slope 20 at the threshold.
        row = affine("e+0.0375*d+0.01*g-0.05*v-0.1")
        random[0][0][:16] = row[:8]
        random[0][1][:16] = row[8]
        random[1][0][:16] = 0
        random[1][0][:16, :16] = torch.eye(16)
        random[2][0].zero_()
        random[2][0][:, :16] = 1.25
        return random
    if arm in ("scratch", "cadence"):
        if arm == "cadence":
            random[-1][1].fill_(-math.log(8))
        return random
    if arm not in (*MASKS, "features"):
        raise ValueError(f"Unknown arm {arm}")
    mask = "111" if arm == "features" else arm
    parts = [
        project(plan[k], source(plan[k]["skill"], seed, flag == "1"))
        for k, flag in zip(WIRES, mask, strict=True)
    ]
    fused = [
        (torch.cat([p[0][0] for p in parts]), torch.cat([p[0][1] for p in parts])),
        (
            torch.block_diag(*(p[1][0] for p in parts)),
            torch.cat([p[1][1] for p in parts]),
        ),
        (
            torch.cat([p[2][0] for p in parts], 1),
            sum(p[2][1] for p in parts) + plan["bias"],
        ),
    ]
    if arm == "features":
        fused[2] = random[2]
    return fused


def stack(layers, device):
    return {
        f"{name}{i}": torch.stack(
            [(s[i][j].T if j == 0 else s[i][j][None]) for s in layers]
        )
        .to(device)
        .contiguous()
        for i in range(3)
        for j, name in enumerate("wb")
    }


def forward(weights, x, shape=None):
    for i in range(3):
        x = torch.baddbmm(weights[f"b{i}"], x, weights[f"w{i}"])
        if i != 2:
            if shape is None or not any(relu for _, relu in shape):
                x = x.tanh()
            else:
                groups = x.split([size[i] for size, _ in shape], -1)
                x = torch.cat(
                    [
                        z.relu() if relu else z.tanh()
                        for z, (_, relu) in zip(groups, shape, strict=True)
                    ],
                    -1,
                )
    return x.squeeze(-1)
