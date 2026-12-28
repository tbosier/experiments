"""Small correctness tests independent of the measured costs."""

import copy
import unittest

import numpy as np
import torch

import lifetime as life
from lifetime_world import H, N, S, Suite, transition


class LifetimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.world = Suite(torch.device("cpu"))

    def test_evaluator_agrees_with_independent_solution(self):
        w = self.world
        self.assertTrue((w.best > w.random).all())
        np.testing.assert_allclose(w.grade(torch.arange(N), w.oracle), 1, atol=1e-6)
        # Uniform initial states make checking every time-independent gate easy.
        yes = torch.ones(1, H, S)
        self.assertAlmostEqual(w.grade(torch.tensor([8]), yes).item(), 0.125)
        self.assertAlmostEqual(w.grade(torch.tensor([9]), yes).item(), -0.125)
        self.assertEqual(transition(6, 15, 1, 0), (15, 0.0))

    def test_balance(self):
        self.assertFalse(set(life.SEEDS) & set(life.RESTART_SEEDS))
        for s in life.SEEDS + life.RESTART_SEEDS:
            o = life.sequences(s)
            self.assertTrue((np.sort(o, axis=0).T == np.arange(N)).all())
            self.assertTrue((np.sort(o) == np.arange(N)).all())

    def test_lossless_low_rank_example(self):
        torch.manual_seed(1)
        a = life.make_net(self.world.dim)
        b = copy.deepcopy(a)
        with torch.no_grad():
            b[0].weight.add_(0.15)
            b[4].bias.add_(1.0)
        patch = life.pack(a, b)
        self.assertEqual(life.size(patch), 2548)
        self.assertEqual(life.size(a.state_dict()), 9476)
        restored = life.unpack(a, patch)
        torch.testing.assert_close(restored(self.world.x), b(self.world.x))

    def test_scratch_has_no_memory_and_probes_are_charged(self):
        torch.manual_seed(2)
        a = life.make_net(self.world.dim)
        critic = life.make_net(self.world.dim, 1.0)
        streams = [life.streams(2, t) for t in range(2)]
        rows, hist = life.sequence(
            self.world, a, critic, np.array([0, 1]), "scratch", streams, 2
        )
        _, k, start, end = life.learn(self.world, 1, a, critic, streams[1])
        np.testing.assert_allclose([k, start, end], rows[1, 1:4])
        self.assertEqual(hist[0, 0], hist[1, 0])
        _, n = life.choose(self.world, 1, a, {0: a}, 2)
        self.assertEqual(n, 128)


if __name__ == "__main__":
    unittest.main()
