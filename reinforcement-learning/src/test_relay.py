import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file

from relay_fuse import (
    WIRES,
    affine,
    assemble,
    forward,
    layout,
    read_plan,
    source,
    stack,
)
from relay_ppo import BATCH, LANES, initial, paired_draws, rollout, update
from relay_world import HORIZON, TEST, Relay, courses, evaluate, training_world
from sleep_agent import CONNECTIVES, controller
from sleep_bench import read_table

ROOT = Path(__file__).resolve().parent.parent


def explicit(plan, seed, x):
    y = plan["bias"]
    for k in WIRES:
        part = plan[k]
        transform = torch.stack([affine(e) for e in part["inputs"]])
        z = x @ transform[:, :8].T + transform[:, 8]
        for i, (w, b) in enumerate(source(part["skill"], seed, True)):
            z = z @ w.T + b
            if i < 2:
                z = z.relu() if part["skill"] in ("logic", "alarm") else z.tanh()
        y = y + z @ torch.tensor(part["coefficients"], dtype=x.dtype)
    return y


class RelayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_affine_only(self):
        np.testing.assert_allclose(
            affine("0.5*(e-d)+0.25").numpy(), [0, 0, 0, -0.5, 0.5, 0, 0, 0, 0.25]
        )
        for expr in [
            "call(v)",
            "5*e",
            "v*t",
            "e**2",
            "h[0]",
            "h/g",
            "unknown",
            "True",
            "1e309",
            "__import__('os')",
        ]:
            with self.assertRaises(ValueError):
                affine(expr)

    def test_assembly(self):
        plan = read_plan()
        x = torch.randn(192, 8)
        for seed in (41, 49):
            w = stack([assemble(seed, "111", plan)], "cpu")
            torch.testing.assert_close(
                forward(w, x[None], layout(plan))[0],
                explicit(plan, seed, x),
                atol=8e-6,
                rtol=1e-5,
            )

    def test_gate_capture_miss_finish_and_auto_reset(self):
        data = torch.zeros((4, 38))
        data[0, 2] = -0.1
        data[0, 3] = 0.8
        data[0, 5] = -0.31
        data[1, 2] = 0.3
        data[3, 0] = 0.12
        world = Relay(data, torch.tensor([[0, 1]]), True)
        self.assertAlmostEqual(float(world.obs()[0, 0, 2]), -0.244, places=5)
        world.tick[:] = 23
        r, done, hit = world.step(torch.tensor([[True, True]]))
        np.testing.assert_allclose(r, [[1.01, -1]])
        self.assertEqual(done.tolist(), [[False, True]])
        self.assertEqual(hit.tolist(), [[True, False]])
        self.assertEqual(world.index.tolist(), [[0, 3]])
        np.testing.assert_allclose(world.obs()[0, :, 0], [0.05, 0.12])
        self.assertAlmostEqual(float(world.y[0, 0]), -0.31)
        world.leg[:] = 11
        world.tick[:] = 23
        world.refresh()
        world.library = torch.cat((data, torch.zeros_like(data)))
        _, done, hit = world.step(torch.tensor([[True, True]]))
        self.assertTrue(done.all() and hit.all())
        self.assertEqual(world.leg.tolist(), [[0, 0]])

    def test_flight_dynamics_and_no_score_after_exit(self):
        data = courses(16, TEST, "cpu")
        world = Relay(data, torch.arange(16).view(1, -1), False)
        first = world.obs()
        world.step(torch.ones_like(world.active))
        self.assertTrue((world.v == 1).all())
        torch.testing.assert_close(world.h, first[..., 0] + 0.05)
        world.step(torch.zeros_like(world.active))
        torch.testing.assert_close(world.v, 0.74 - 0.04 * world.g)
        for a in [-1, 1]:
            self.assertEqual(
                int(
                    evaluate(
                        lambda x, a=a: a * torch.ones_like(x[..., 0]), 1, data
                    ).sum()
                ),
                0,
            )
        self.assertEqual(HORIZON, 288)

    def test_gradient_and_sampling_isolation(self):
        seeds = [41, 42]
        plan = read_plan()
        arms = ["scratch", "111"]
        device = torch.device("cpu")
        a, c, opt = initial(seeds, arms, plan, device)
        x = training_world(seeds, 2, LANES, BATCH, device)
        u, p = next(paired_draws(seeds, 2, 1, device))
        torch.testing.assert_close(x.obs()[:2], x.obs()[2:])
        torch.testing.assert_close(u[:, :2], u[:, 2:])
        torch.testing.assert_close(p[:, :2], p[:, 2:])
        batch = rollout(a, c, x, u, layout(plan))
        self.assertTrue(torch.isfinite(batch[-1]).all())
        update(a, c, opt, batch, p[:1], 0.001, layout(plan))
        a1, c1, opt1 = initial(seeds[:1], arms[:1], plan, device)
        update(a1, c1, opt1, [z[:1] for z in batch], p[:1, :1], 0.001, layout(plan))
        for key in a1:
            torch.testing.assert_close(a1[key][0], a[key][0], rtol=2e-5, atol=3e-6)

    def test_note_lookup_and_controller(self):
        weights = load_file(str(ROOT / "sleep/logic_agent.safetensors"))
        bits = (np.array([0, 0, 1, 1], bool), np.array([0, 1, 0, 1], bool))
        for i, name in enumerate(CONNECTIVES):
            np.testing.assert_equal(
                read_table(np.arange(16).reshape(4, 4), name, bits),
                4 * i + np.arange(4),
            )
            answers = [
                bits[0] & bits[1],
                bits[0] | bits[1],
                bits[0] ^ bits[1],
                ~bits[0] | bits[1],
            ]
            np.testing.assert_array_equal(
                controller(weights, name, bits) > 0.5, answers[i]
            )
