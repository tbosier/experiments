"""Synthetic tests for the non-LLM baseline, independent of evaluation data."""

import unittest

import numpy as np

if __package__:
    from .sleep_baseline import infer
else:
    from sleep_baseline import infer


class SleepBaselineTests(unittest.TestCase):
    def test_shortest_rules_ignore_spurious_constants_and_use_x0_first(self):
        logs = [
            {
                "ordinary": ["11000000", "11111111"],
                "clear_only": ["01000000"],
                "incidents": [],
            },
            {
                "ordinary": ["00000000", "11111110"],
                "clear_only": ["00000001"],
                "incidents": [],
            },
        ]
        result = infer(logs)
        self.assertEqual(result.shape, (2, 256))
        self.assertEqual(result.dtype, np.bool_)
        np.testing.assert_array_equal(result[0], np.arange(256) % 2 == 1)
        np.testing.assert_array_equal(result[1], np.arange(256) < 128)

    def test_union_of_routine_and_widespread_incidents(self):
        log = {
            "ordinary": ["10000000", "10111111"],
            "clear_only": ["00000000"],
            "incidents": [
                ["01000000", 0, 2, 2, 2],
                ["01111111", 0, 3, 3, 3],
                ["00100000", 1, 1000, 5, 5],
                ["00010000", 0, 900, 1, 1],
                ["00001000", 2, 800, 3, 1],
            ],
        }
        np.testing.assert_array_equal(infer([log])[0], np.arange(256) % 4 != 0)

    def test_ties_prefer_lower_sensor_index_regardless_of_log_order(self):
        log = {
            "ordinary": ["11000000", "11111111"],
            "clear_only": ["00000000"],
            "incidents": [],
        }
        expected = np.arange(256) % 2 == 1
        np.testing.assert_array_equal(infer([log])[0], expected)
        log["ordinary"].reverse()
        np.testing.assert_array_equal(infer([log])[0], expected)

    def test_inseparable_observations_use_only_exact_matches(self):
        log = {
            "ordinary": ["10000000", "01000000"],
            "clear_only": ["00000000"],
            "incidents": [],
        }
        np.testing.assert_array_equal(np.flatnonzero(infer([log])[0]), [1, 2])

    def test_empty_input_and_absent_positive_evidence(self):
        self.assertEqual(infer([]).shape, (0, 256))
        log = {"ordinary": [], "clear_only": [], "incidents": []}
        self.assertFalse(infer([log]).any())


if __name__ == "__main__":
    unittest.main()
