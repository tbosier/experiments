import unittest
from types import SimpleNamespace

import numpy as np
import torch

from analyze import crossing
from learner import (
    Bandit,
    World,
    concatenate,
    evaluate,
    greedy_score,
    initial,
    train_maze,
)
from recall import score
from sequence import FirstPass
from tasks import (
    CELLS,
    FORMULAS,
    GLYPHS,
    MARKED,
    OPEN,
    TRUTH,
    codebook,
    generate,
    move_goal,
    pack_actions,
    unpack_actions,
)


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.cpu = torch.device("cpu")
        cls.maps = [generate(i, 1) for i in range(5)]

    def test_logic(self):
        for j, features in enumerate(FORMULAS):
            p, q, x, y = features[:4] > 0
            a, b = bool(p) != bool(x), bool(q) != bool(y)
            expected = [a and b, a or b, a != b, (not a) or b][features[4:].argmax()]
            self.assertEqual(expected, TRUTH[j])
        self.assertEqual(int(TRUTH.sum()), 36)
        for fold in range(4):
            mask = ((np.arange(64) >> 2) & 3) == fold
            train = codebook(TRUTH, ~mask)
            test = codebook(TRUTH, mask)
            self.assertTrue(set(train.ravel()).isdisjoint(test.ravel()))
            self.assertEqual(len(set(test.ravel())), 16)

    def test_bandit_answers_are_unambiguous(self):
        x, y = Bandit(4, self.cpu, 113).draw(80)
        tokens = x.numpy().reshape(4, 80, 4, -1)
        for offset, table, truth, answers in (
            (0, FORMULAS, TRUTH, y[4:]),
            (8, GLYPHS, MARKED, y[:4]),
        ):
            ids = (tokens[:, :, :, None, offset : offset + 8] == table).all(-1)
            self.assertTrue((ids.sum(-1) == 1).all())
            expected = truth[ids.argmax(-1)]
            self.assertTrue((expected.sum(-1) == 1).all())
            np.testing.assert_array_equal(expected.argmax(-1), answers.numpy())

    def test_maps(self):
        for i, m in enumerate(self.maps):
            b = generate(i, 2)
            self.assertEqual(m.goal, b.goal)
            self.assertFalse(np.array_equal(m.edges, b.edges))
            self.assertNotEqual(move_goal(b, i).goal, b.goal)
            self.assertTrue((m.distances() >= 0).all())
            for cell, neighbors in enumerate(m.edges):
                for direction, dest in enumerate(neighbors):
                    if dest != cell:
                        self.assertEqual(m.edges[dest, (direction + 2) % 4], cell)
            for maze in [m, m.recode([33, i])]:
                np.testing.assert_array_equal(
                    TRUTH[maze.codes], maze.edges != np.arange(CELLS)[:, None]
                )
                self.assertTrue((maze.features("gates")[:, :, OPEN] == 0).all())

    def test_reader_uses_predictions(self):
        # Deliberately give the reader exactly wrong bits to catch oracle leakage.
        features = World(
            self.maps, self.cpu, np.tile(~TRUTH, (len(self.maps), 1))
        ).features
        torch.testing.assert_close(features[0, ..., OPEN], -features[-1, ..., OPEN])

    def test_fast_score_matches_rollouts(self):
        x, edges, goals = World(self.maps, self.cpu).groups(1)
        rng = np.random.default_rng(9)
        q = torch.tensor(rng.normal(size=x.shape[:2]))
        for m, values in zip(self.maps, q.view(-1, CELLS, 4)):
            values[:32] = torch.tensor(-m.distances()[m.edges[:32]], dtype=q.dtype)
        actions = q.view(-1, CELLS, 4).argmax(2).numpy()
        expected = score(self.maps, actions)
        np.testing.assert_allclose(
            greedy_score(q, edges, goals).numpy(), expected, atol=1e-6
        )
        blob = pack_actions(actions)
        self.assertEqual(len(blob), len(self.maps) * 16)
        np.testing.assert_array_equal(actions.ravel(), unpack_actions(blob))

    def test_capped_confirmation(self):
        curves = np.array(
            [[1, 0.5, 1, 1, 1, 0.2], [0, 0.9, 0.9, 0.8, 1, 1], [0, 0, 0, 0.95, 1, 1]]
        )
        index, reached = crossing(curves)
        np.testing.assert_array_equal(index, [4, 5, 5])
        np.testing.assert_array_equal(reached, [True, False, True])

    def test_first_qualifying_weights_are_preserved(self):
        state = initial([82, 83], self.cpu)
        tracker = FirstPass(state)
        for i in range(6):
            state["b2"].fill_(i)
            tracker(
                i,
                torch.tensor([float(i >= 1), 0.0]),
                SimpleNamespace(params=state),
                i == 5,
            )
        self.assertEqual(tracker.hit.tolist(), [True, False])
        self.assertEqual(tracker.saved["b2"].flatten().tolist(), [3, 5])

    def test_arms_isolated_and_replay_resets(self):
        cfg = SimpleNamespace(
            batch=4,
            steps=12,
            interval=2,
            buffer_steps=3,
            gamma=0.94,
            replay=8,
            rng=132,
            lr=0.003,
            target_period=3,
            decay_steps=8,
        )
        w = World(self.maps, self.cpu)
        state = initial(range(len(self.maps)), self.cpu)
        frozen = {k: t.clone() for k, t in state.items()}
        dual = concatenate(state, state)
        trained, curve, _ = train_maze(dual, w, cfg, 1, 2)
        np.testing.assert_equal(curve[:5], curve[5:])
        for k in state:
            torch.testing.assert_close(trained[k][:5], trained[k][5:])
            torch.testing.assert_close(state[k], frozen[k])
        x, edges, goals = w.groups(2)
        np.testing.assert_allclose(
            greedy_score(evaluate(trained, x), edges, goals), curve[:, -1]
        )
        again, _, _ = train_maze(dual, w, cfg, 1, 2)
        for k in trained:
            torch.testing.assert_close(trained[k], again[k])


if __name__ == "__main__":
    unittest.main()
