"""Validate the patch algebra and split boundaries with tiny CPU tensors."""

import unittest

import numpy as np
import torch

from chain import HOLD, PIECES, divide
from compress import apply_patch, factors
from controls import LowRank
from wiki import losses, restore


class Tests(unittest.TestCase):
    def test_factor_orientation(self):
        torch.manual_seed(12)
        for n, m in ((19, 7), (7, 19), (12, 12)):
            x = torch.randn(n, m)
            u, s, v = torch.linalg.svd(x, full_matrices=False)
            a, b, e = factors(x, 4)
            torch.testing.assert_close(e.float(), s.square(), rtol=1e-4, atol=1e-6)
            torch.testing.assert_close(
                a.float() @ b.float(),
                (u[:, :4] * s[:4]) @ v[:4],
                rtol=0.002,
                atol=0.002,
            )
        a, b, e = factors(torch.zeros(7, 9), 4)
        self.assertFalse((a.float() @ b.float()).any())

    def test_patch_reset_and_sequence(self):
        base = {"w": torch.ones(6, 8)}
        params = {"w": base["w"].clone()}
        m = {"w.a": torch.randn(6, 2), "w.b": torch.randn(2, 8)}
        delta = m["w.a"] @ m["w.b"]
        apply_patch(params, base, m)
        apply_patch(params, base, m)
        torch.testing.assert_close(params["w"], base["w"] + delta)
        apply_patch(params, params, m)
        torch.testing.assert_close(params["w"], base["w"] + 2 * delta)
        restore(params, base)
        self.assertTrue(torch.equal(params["w"], base["w"]))

    def test_same_held_out_windows(self):
        x = torch.arange(9934)
        chunks, reserved = divide(x)
        parts = reserved.view(PIECES, HOLD)
        recovered = torch.cat(
            [v for pair in zip(chunks, parts, strict=True) for v in pair]
        )
        self.assertTrue(torch.equal(recovered, x))
        self.assertEqual(len(reserved), 256)
        self.assertEqual(sum((len(c) + 15) // 16 for c in chunks), 605)

    def test_direct_update_folds_into_one_matrix(self):
        a = LowRank(torch.nn.Linear(7, 5, bias=False))
        x = torch.randn(4, 7)
        torch.testing.assert_close(a(x), a.layer(x))
        with torch.no_grad():
            a.up.normal_()
        torch.testing.assert_close(a(x), x @ (a.layer.weight + 2 * a.up @ a.down).T)

    def test_loss_uses_the_next_token(self):
        x = torch.tensor([[0, 1, 0]])
        l = losses(torch.tensor([[[0.0, 5.0], [5.0, 0.0]]]), x)
        np.testing.assert_allclose(l.numpy(), np.log1p(np.exp(-5)), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
