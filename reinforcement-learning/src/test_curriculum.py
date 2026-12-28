import unittest

import numpy as np
import torch

from compose import OUTCOMES, bundle, experience, order_of_tasks
from curriculum import expand
from learner import evaluate, greedy_score, initial
from locks import LEFT, RIGHT, STATES, LockedWorld, rooms, statements
from memory import decode, update, values
from rules import (
    CODES,
    FEATURES,
    FIRST,
    FULL,
    LINKS,
    PAIRS,
    POOLS,
    SECOND,
    TRUTH,
    Menus,
    schedule,
)
from tasks import CELLS, DIM, OPEN


class CurriculumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.cpu = torch.device("cpu")

    def test_all_predicates(self):
        for code in range(CODES):
            a = {i for i in range(6) if code & (1 << i)}
            b = {i for i in range(6) if code & (64 << i)}
            seen = set()
            pending = {0}
            while pending:
                node = pending.pop()
                seen.add(node)
                pending.update(
                    j
                    for k, (i, j) in enumerate(LINKS)
                    if i == node and j not in seen and code & (1 << k)
                )
            expected = [
                b <= a,
                bool(a & b),
                not a & b,
                len(a & b) == 1,
                code % 64 >= code // 64,
                4 in seen,
            ]
            self.assertEqual(expected, TRUTH[:6, code].tolist())

    def test_split_and_schedule(self):
        np.testing.assert_array_equal(
            np.sort(np.concatenate(list(POOLS.values()))), np.arange(CODES)
        )
        rows = schedule()
        for mask in range(1, FULL + 1):
            counts = np.bincount(rows[mask], minlength=6)
            self.assertEqual(
                counts.tolist(),
                [60 // mask.bit_count() if mask & (1 << i) else 0 for i in range(6)],
            )

    def test_menus_without_labels(self):
        menus = Menus("practice", 3, self.cpu, 110)
        x, y, tags = menus.draw(torch.arange(1, PAIRS + 1), 24)
        x = x.view(PAIRS, 3, 24, 4, FEATURES).numpy()
        correct = np.ones(x.shape[:-1], dtype=bool)
        used = np.zeros_like(correct, dtype=int)
        for slot in (FIRST, SECOND):
            block = x[..., slot]
            active = block[..., 12:].sum(-1) > 0
            rule = block[..., 12:].argmax(-1)
            bits = ((block[..., :12] > 0) * (1 << np.arange(12))).sum(-1)
            self.assertTrue(np.isin(bits[active], POOLS["practice"]).all())
            correct &= (~active) | TRUTH[rule, bits]
            used += active
        self.assertTrue((used[:-1] == 1).all())
        self.assertTrue((used[-1] == 2).all())
        self.assertTrue((correct.sum(-1) == 1).all())
        np.testing.assert_array_equal(
            correct.argmax(-1), np.broadcast_to(y.numpy(), tags.shape)
        )

    def test_never_trained_pairings(self):
        rng = np.random.default_rng(54)
        ctx = order_of_tasks(range(4))[:, 0]
        self.assertEqual(set(ctx), set(range(4)))
        pairings = []
        for split in ("adapt", "confirmation"):
            q = bundle(rng, ctx, 128, split)
            tags, codes, answers = q
            pairings.append({tuple(sorted(item)) for item in tags.reshape(-1, 2)})
            self.assertTrue(np.isin(codes, POOLS[split]).all())
            predicates = TRUTH[tags[:, :, None, :], codes]
            index = predicates[..., 0].astype(int) * 2 + predicates[..., 1]
            ok = OUTCOMES[ctx[:, None, None], index]
            self.assertTrue((ok.sum(2) == 1).all())
            np.testing.assert_array_equal(ok.argmax(2), answers)
            tables = np.tile(TRUTH[None, None, None, :6], (1, len(ctx), 2, 1, 1))
            raw, features, _ = experience(q, ctx, torch.tensor(tables))
            self.assertTrue((raw[..., :DIM] == 0).all())
            np.testing.assert_array_equal(
                features[..., :2].numpy() > 0, predicates.reshape(4, -1, 2)
            )
            np.testing.assert_array_equal(decode(q, tables)[0][0], index)
        self.assertEqual([len(s) for s in pairings], [9, 6])
        self.assertFalse(pairings[0] & pairings[1])

    def test_memory_uses_chosen_rewards_only(self):
        memory = np.zeros((1, 1, 4, 4, 2), np.uint16)
        context = np.array([2])
        bits = np.array([[[[0, 1, 2, 3], [0, 1, 2, 3]]]])
        update(memory, context, (bits, np.array([[2, 1]])), np.array([[2, 0]]))
        np.testing.assert_array_equal(values(memory)[0, 0, 2], [0, 0.5, 1, 0.5])
        self.assertEqual(memory[..., 1].sum(), 2)

    def test_new_inputs_preserve_old_function(self):
        before = initial([3, 4], self.cpu)
        after = expand(before, [3, 4])
        x = torch.randn(2, 32, DIM)
        torch.testing.assert_close(
            evaluate(before, x),
            evaluate(after, torch.nn.functional.pad(x, (0, FEATURES - DIM))),
        )

    def test_rooms_require_key(self):
        for i in range(40):
            board = rooms(i, 1)
            self.assertEqual(len(board.starts), 31)
            self.assertIn(board.key, LEFT)
            self.assertIn(board.goal - CELLS, RIGHT)
            self.assertEqual(board.edges[board.bridge, 1], board.bridge)
            self.assertEqual(
                board.edges[board.bridge + CELLS, 1], board.bridge + 1 + CELLS
            )
            self.assertFalse(np.isin(board.edges[LEFT], RIGHT).any())
            self.assertTrue((board.edges[CELLS:] >= CELLS).all())
            possible = {board.goal}
            for _ in range(STATES):
                new = possible | set(
                    np.flatnonzero(np.isin(board.edges, list(possible)).any(1))
                )
                if new == possible:
                    break
                possible = new
            self.assertTrue(set(board.starts) <= possible)
            for repeat, split in enumerate(("adapt", "confirmation")):
                tags, codes = statements(board, i, 1, split, repeat)
                self.assertTrue(np.isin(codes, POOLS[split]).all())
                truth = TRUTH[tags, codes].all(0)
                np.testing.assert_array_equal(
                    truth, board.edges != np.arange(STATES)[:, None]
                )

    def test_false_reader_can_fail(self):
        n = 2
        tables = np.zeros((3, n, 2, 6, CODES), dtype=bool)
        model = expand(initial(range(n), self.cpu), range(n))
        w = LockedWorld(
            range(n), 1, self.cpu, tables, model, ["mixed_reader", "oracle"]
        )
        x, edges, goals = w.groups(2)
        self.assertTrue((x[:n, :, OPEN] == -1).all())
        self.assertTrue((x[n:, :, OPEN] == 1).any())
        self.assertTrue((w.direct[..., OPEN] == 0).all())
        self.assertTrue((w.eval_starts < CELLS).all())
        self.assertFalse(torch.eq(w.train_starts, w.goals).any())
        no_motion = torch.zeros(2 * n, STATES, 4)
        score = greedy_score(no_motion, edges, goals, w.eval_starts.repeat(2, 1))
        self.assertTrue((score == 0).all())


if __name__ == "__main__":
    unittest.main()
