"""Check orientation, masking, adapters and the accounting rules without retraining."""

import unittest

import numpy as np
import torch

from connections import SLICES, archived, check_frozen, metrics, restrict, spectrum
from connections_extra import attach, compress
from connections_pairs import combine
from connections_probe import intervention
from relay_fuse import layout, read_plan, source, stack
from relay_ppo import BATCH, STRIDE, initial
from relay_sleep import raw_size
from timing import SNAPSHOTS, consolidate, frozen, train
from timing_report import threshold


class ConnectionsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_histories_start_at_zero(self):
        base = archived(41, "combined")
        self.assertEqual(sum(p.numel() for p in base.parameters()), 4996)
        self.assertFalse(metrics(base).any())
        np.testing.assert_allclose(
            spectrum(np.eye(32)), [np.sqrt(32), 32, 32, 29, 31, 32, 1 / 32]
        )
        np.testing.assert_allclose(spectrum(np.ones((32, 32))), [32, 1, 1, 1, 1, 1, 1])

    def test_exchange_of_specialists(self):
        pair = combine(41, 42)
        a = archived(41, "combined")
        b = archived(42, "combined")
        x = torch.randn(17, 8)
        torch.testing.assert_close(pair(x)[:, [0, 1, 3]], a(x)[:, [0, 1, 3]])
        torch.testing.assert_close(pair(x)[:, 2], b(x)[:, 2])

    def test_mask_applies_before_gradient_clipping(self):
        for arm, count in (("full", 4996), ("cross", 2048), ("blocked", 2948)):
            actor = archived(42, "combined")
            initial = {k: v.clone() for k, v in actor.state_dict().items()}
            restrict(actor, arm)
            opt = torch.optim.Adam(actor.parameters())
            loss = sum(p.sum() for p in actor.parameters())
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
            self.assertAlmostEqual(norm.item(), count**0.5, places=4)
            opt.step()
            check_frozen(actor, initial, arm)
            self.assertEqual(
                sum(
                    int((t != initial[k]).sum()) for k, t in actor.state_dict().items()
                ),
                count,
            )

    def test_cut_changes_only_the_requested_side(self):
        w = archived(44, "policy")[2].weight.detach()
        for name, group in (
            ("cut_steering_to_throttle", (slice(32, None), slice(None, 32))),
            ("cut_throttle_to_steering", (slice(None, 32), slice(32, None))),
        ):
            desired = w.clone()
            desired[group] = 0
            self.assertTrue(torch.equal(intervention(44, name)[2].weight, desired))

    def test_rank_one_export_and_reconnection(self):
        base = archived(43, "combined")
        tuned = archived(43, "combined")
        with torch.no_grad():
            for sl in SLICES:
                tuned[2].weight[sl].copy_(
                    torch.arange(32.0)[:, None] * torch.linspace(-1, 1, 32)[None, :]
                )
        factors = compress(tuned, 1)
        self.assertEqual(
            sum(v.numel() * v.element_size() for v in factors.values()), 512
        )
        result = attach(base, factors)
        torch.testing.assert_close(result[2].weight, tuned[2].weight)
        x = torch.randn(32, 8)
        torch.testing.assert_close(result(x), tuned(x), rtol=1e-4, atol=1e-4)

    def test_replayed_teacher_is_never_updated(self):
        device = torch.device("cpu")
        plan = read_plan()
        pilot = stack([source(plan["full"]["skill"], 41, True)], device)
        original = frozen(pilot)
        flight = frozen(initial([41], ["111"], plan, device)[0])
        target = frozen(flight)
        ts, students = consolidate(
            pilot, flight, layout(plan), 41, device, steps=SNAPSHOTS[0]
        )
        self.assertEqual(len(ts), 1)
        self.assertGreater(ts[0], 0)
        self.assertEqual(raw_size(students[0]), 20500)
        self.assertEqual(raw_size(pilot) + raw_size(flight), 91156)
        for a, b in ((pilot, original), (flight, target)):
            self.assertTrue(all(torch.equal(v, b[k]) for k, v in a.items()))

    def test_cost_is_second_success_or_cap(self):
        curve = np.array(
            [[0, 10, 0], [10, 9, 1], [20, 11, 2], [30, 10, 3], [40, 12, 4]]
        )
        self.assertEqual(threshold(curve, 10), (30, 3, True))
        self.assertEqual(threshold(curve, 11), (40, 4, False))

    def test_small_cpu_timing_run(self):
        self.assertEqual(STRIDE, 4 * BATCH)
        checks, setup, first, final = train(
            41, "scratch", read_plan(), torch.device("cpu"), STRIDE
        )
        np.testing.assert_array_equal(checks[:, 0], [0, STRIDE])
        self.assertGreater(checks[-1, 3], checks[-1, 2])
        self.assertGreater(setup, 0)
        self.assertIsNone(first)
        self.assertTrue(all(not v.requires_grad for v in final.values()))


if __name__ == "__main__":
    unittest.main()
