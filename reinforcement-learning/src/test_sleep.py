import unittest

import numpy as np
import torch

from compose import OUTCOMES, controller
from sleep_agent import logic, warehouse
from sleep_logic import accuracy, consolidate, inputs
from sleep_policy import plans, select
from sleep_world import (
    COST,
    DAYS,
    NEW,
    SPECIAL,
    Logs,
    development_examples,
    generate,
    summarize,
)


class SleepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_logic_inputs_and_four_choice_scores(self):
        x = inputs(torch.device("cpu"))
        for i, row in enumerate(x.numpy()):
            self.assertEqual(row[:2].tolist(), [1 if i & 2 else -1, 1 if i & 1 else -1])
            self.assertEqual(row[2:].argmax(), i // 4)
        labels = torch.tensor([[[1], [2], [3], [0]]])
        idx = torch.tensor(
            [[[[0, 3, 1, 2]], [[4, 4, 5, 4]], [[8, 11, 11, 10]], [[12, 14, 14, 14]]]]
        )
        np.testing.assert_array_equal(
            accuracy(
                torch.tensor(OUTCOMES, dtype=torch.float).reshape(1, 16), (idx, labels)
            ),
            np.ones((1, 1, 4)),
        )

    def test_consolidation_uses_empirical_means(self):
        # Deliberately reward the *opposite* of each logical relation.
        goal = ~OUTCOMES
        counts = np.stack([10 * goal, np.full_like(goal, 10, dtype=int)], axis=-1)[None]
        prior = controller([0], torch.device("cpu"))
        _, history, teacher = consolidate(prior, counts, 133)
        np.testing.assert_array_equal(teacher.numpy().reshape(4, 4), goal)
        np.testing.assert_array_equal(history[-1, 1].reshape(4, 4).numpy() > 0.5, goal)
        with self.assertRaises(ValueError):
            consolidate(prior, counts * 0, 133)

    def test_disjoint_signals_and_hidden_local_causes(self):
        logs, truth = generate(4, 1001)
        row = np.arange(4)[:, None]
        self.assertFalse(truth.withheld[row, logs.pattern].any())
        np.testing.assert_array_equal(
            (truth.withheld & truth.warning).sum(1), np.ones(4)
        )
        self.assertFalse(
            (truth.local & (truth.ordinary | truth.warning)[row, logs.pattern]).any()
        )
        np.testing.assert_array_equal(truth.local.sum(1), np.full(4, SPECIAL))
        persistent = truth.warning[row, logs.pattern] | truth.local
        self.assertFalse(logs.visits[:, :, :, :2][:, persistent].any())
        visits = logs.visits.sum(3)
        for d in range(DAYS + 1):
            self.assertTrue(
                ((visits[d] > 0) & (visits[:d].sum(0) == 0)).sum(1).min() >= NEW
            )

    def test_distinct_site_support_and_gating(self):
        pattern = np.array([[0, 0, 0, 1]])
        records = np.array([[[0, 0, 9], [1, 0, 0], [1, 0, 0], [0, 4, 0]]])
        observed, _, _ = summarize(pattern, records)
        self.assertEqual(observed[0, 0].tolist(), [2, 0, 9, 3, 1, 1, 1])
        estimate = np.full((1, 256), -2.0)
        y, w = plans(observed, estimate)
        self.assertAlmostEqual(y[0, 0, 0], 9 / 11, places=6)
        self.assertAlmostEqual(y[2, 0, 0], 1 / 3, places=6)
        self.assertEqual(w[3, 0, 1], 0)  # Unsupported go prediction.
        self.assertTrue((w[:, :, 2:] == 0).all())

    def test_development_excludes_same_key_from_transfer(self):
        visits = np.zeros((DAYS + 1, 1, 3, 3), int)
        visits[0, 0, 0, 2] = 1
        visits[0, 0, 2, 0] = 1
        visits[1, 0, 0, 2] = 10
        visits[1, 0, 1, 0] = 2
        (_, other), (_, same) = development_examples(
            Logs(np.array([[8, 8, 10]]), visits)
        )
        np.testing.assert_array_equal(other, [-1])
        np.testing.assert_array_equal(same, [10 * COST, 0, 0, 0])

    def test_cap_disagreement_support_and_decay(self):
        records = np.array([[[0, 0, 2], [0, 0, 1], [4, 0, 0], [0, 0, 0], [1, 0, 0]]])
        values = np.array([[4, 9, -8, 0, 20.0]])
        prior = np.array([[0, 0, 0, 12, 0.0]])
        decisions = np.array([[False, True, True, False, False]])
        out = select("forecast", records, values, decisions, prior, 2)
        np.testing.assert_array_equal(out, [[0, 0, -8, 6, 0]])
        self.assertFalse(select("forecast", records, values, decisions, prior, 0).any())
        np.testing.assert_array_equal(
            select("all", records, values, decisions, prior, 2),
            [[2 * COST, COST, -4, 12, -1]],
        )

    def test_portable_agent_input_validation(self):
        with self.assertRaises(ValueError):
            warehouse({}, 256)
        with self.assertRaises(ValueError):
            logic({}, "implies", [[0, 100, 6, 5]])


if __name__ == "__main__":
    unittest.main()
