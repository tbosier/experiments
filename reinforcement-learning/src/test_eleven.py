"""Input separation, checkpoint reuse, and retention invariants for town eleven."""

import tempfile
import unittest
from pathlib import Path

import torch

import child_agent as ca
import eleven
import eleven_cache as cache
from child_world import FERRY, LOGIC, N, World
from eleven_local import Local
from eleven_sleep import consolidate


class ElevenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.dev = torch.device("cpu")
        cls.w = eleven.Eleven(cls.dev)
        cls.folder = eleven.ROOT / "bases"
        cls.entry = eleven.read_index(cls.folder)["64-1201"]
        cls.base, cls.old = cache.restore(cls.folder, cls.entry, cls.dev)

    def test_old_symbols_and_new_observations(self):
        w = self.w
        original = World(self.dev)
        self.assertTrue(torch.equal(w.x[: w.old_rows], original.x))
        self.assertEqual(original.x[:, 43:].count_nonzero(), 0)
        self.assertEqual(w.x[w.pier :, 43:].sum(), 10)
        self.assertTrue(
            torch.equal(
                w.x[w.permit :, :43],
                original.x[w.start[LOGIC] : w.start[LOGIC] + 8, :43],
            )
        )
        cases = {
            tuple(eleven.local_rule(i, self.dev).tolist()) for i in range(1201, 1205)
        }
        self.assertEqual(len(cases), 4)
        bits = torch.tensor([0, 1])
        a, b = [w.town(bits, mode, 96, w.generator(23)) for mode in eleven.VARIANTS]
        c = w.town(1 - bits, "standard", 96, w.generator(23))
        self.assertTrue((a.actions() == 960).all())
        self.assertTrue(torch.equal(a.scene, c.scene))
        self.assertTrue(
            torch.equal(a.expected[:, :, FERRY], 1 - c.expected[:, :, FERRY])
        )
        self.assertEqual(int(a.expected[:, :, FERRY].sum()), 48)
        self.assertTrue(
            torch.equal(a.expected[:, :, LOGIC], 1 - b.expected[:, :, LOGIC])
        )
        self.assertTrue((b.scene[:, :, LOGIC] >= w.permit).all())
        self.assertTrue(torch.equal(a.route, b.route))
        self.assertTrue((a.scene[:, :, FERRY] >= w.old_rows).all())

    def test_replay_and_frozen_boundaries(self):
        w = self.w
        before = ca.snapshot(self.base)
        data = eleven.Practice(w, 1201, "reversed", 1)
        policy, metric = eleven.practice(w, self.base, data, 1, Local)
        self.assertEqual(metric["actions"], 960)
        self.assertEqual(policy.w["cue"].nbytes, 40)
        for k in self.base:
            self.assertTrue(torch.equal(self.base[k], before[k]))
        self.assertEqual(policy.count[:, w.start[FERRY] : w.old_rows].sum().item(), 0)
        teacher = policy.teacher()
        self.assertEqual(teacher[:, : w.old_rows].sum().item(), 0)
        torch.testing.assert_close(teacher.sum(), torch.tensor(1.0))
        rest, memory = consolidate(w, self.base, self.old, teacher, 0, 0.5)
        torch.testing.assert_close(memory.sum(), torch.tensor(1.0))
        for k in rest:
            self.assertTrue(torch.equal(rest[k], before[k]))

    def test_failed_cache_checks(self):
        self.assertEqual(self.old.nbytes, 7856)
        self.assertEqual(self.entry["actions"], 19200)
        self.assertEqual(len(self.entry["test"]), N)
        with self.assertRaises(ValueError):
            cache.restore(self.folder, {**self.entry, "recipe": "obsolete"}, self.dev)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / self.entry["file"]).write_bytes(b"broken")
            with self.assertRaises(ValueError):
                cache.restore(Path(tmp), self.entry, self.dev)


if __name__ == "__main__":
    unittest.main()
