"""Small tests for note selection, teacher isolation, optimizer independence and scoring."""

import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file

import selection_eval as evaluate
import selection_one as single
import selection_pick as pick
import selection_replay as replay
import selection_results as results
import selection_train as train


class SelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.root = Path(__file__).resolve().parents[1] / "lander/selection"

    def test_duplicate_actions_and_ties(self):
        features = torch.tensor([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
        sim, sigma = pick.kernel(features, torch.tensor([0, 0, 1]))
        self.assertTrue(torch.isfinite(sigma))
        self.assertTrue(
            torch.equal(
                sim, torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
            )
        )
        order = pick.greedy(sim, torch.ones(3), 3)
        self.assertEqual(order.tolist(), [0, 2, 1])
        self.assertEqual(
            pick.greedy(sim, torch.tensor([1.0, 1.0, 3.0]), 3).tolist(), [2, 0, 1]
        )

    def test_balance_uses_each_candidate_once(self):
        a = torch.tensor([0, 0, 0, 0, 2, 2, 3])
        for perm in (torch.arange(len(a)), torch.arange(len(a) - 1, -1, -1)):
            pos = pick.balanced(a, perm)
            self.assertEqual(len(pos.unique()), len(a))
            self.assertEqual(set(a[pos[:3]].tolist()), {0, 2, 3})
            self.assertEqual(set(a[pos[3:5]].tolist()), {0, 2})

    def test_batch_has_no_cross_replica_gradient(self):
        template = load_file(self.root / "archived/flight-only.safetensors")
        indices = [replay.slice_net(template, i) for i in (0, 1)]
        cpu = torch.device("cpu")
        pair = train.Parallel(replay.stack(indices), cpu)
        x = torch.randn_like(pair.obs)
        y = torch.randn_like(pair.land)
        slopes = torch.randn_like(pair.fly)
        pair.restart(replay.stack(indices))
        pair.obs.copy_(x)
        pair.land.copy_(y)
        pair.fly.copy_(slopes)
        pair.step()
        for i, weights in enumerate(indices):
            solo = train.Parallel(weights, cpu)
            solo.restart(weights)
            solo.obs.copy_(x[i])
            solo.land.copy_(y[i])
            solo.fly.copy_(slopes[i])
            solo.step()
            for key, t in solo.net.items():
                # Compare the gradients directly before any Adam rescaling.
                torch.testing.assert_close(
                    pair.net[key].grad[i], t.grad[0], rtol=1e-4, atol=3e-6
                )

    def test_starting_weights(self):
        for seed in (201, 232):
            paths = self.root / "prep" / str(seed)
            meta = results.read(paths / "transfer.json")
            state = load_file(paths / "start.safetensors")
            actor = {
                name: replay.slice_net(state, j)
                for j, name in enumerate(meta["histories"])
            }
            a = actor["former"]
            b = actor["reset"]
            c = actor["fresh"]
            d = actor["flight"]
            for name in ("w2", "b2"):
                self.assertTrue(torch.equal(b[name][..., :4], c[name][..., :4]))
                self.assertTrue(torch.equal(c[name][..., :4], d[name][..., :4]))
                self.assertTrue(torch.equal(a[name][..., 4], b[name][..., 4]))
            for key in ("w0", "w1", "b0", "b1"):
                self.assertTrue(torch.equal(a[key], b[key]))
            self.assertFalse(torch.equal(a["w1"], d["w1"]))

    def test_protocol_and_five_draws(self):
        folders = [
            self.root / "archived/41",
            self.root / "screen/41",
            self.root / "confirm/201",
            self.root / "reference/201",
        ]
        for folder in folders:
            split = folder.parent.name
            rows = results.read(folder / "index.json")["rows"]
            self.assertEqual(
                [results.measured(split, r) for r in rows],
                [evaluate.scheduled(split, r) for r in rows],
            )
        fake = [
            {
                "split": "screen",
                "source": "real",
                "history": "former",
                "method": "uniform",
                "steps": 512,
                "notes": 64,
                "seed": seed,
                "landing": float(draw == 0),
            }
            for seed in (41, 42)
            for draw in range(5)
        ]
        self.assertEqual(
            results.series(fake, "screen", "real", method="uniform"), {41: 0.2, 42: 0.2}
        )
        for split in ("screen", "archived", "confirm"):
            tests, check = evaluate.starts(split)
            self.assertEqual(len(set(tests + check)), 132)
        for split in ("archived", "confirm"):
            self.assertEqual(evaluate.starts(split), evaluate.starts(split + "_mid"))
        self.assertEqual(evaluate.starts("reference"), evaluate.starts("confirm"))

    def test_extract_only_the_chosen_notes(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "one"
            single.extract(self.root, out, 201, "former", "weighted", 16, 0)
            notes = load_file(out / "notes.safetensors")["examples"]
            self.assertEqual(notes.nbytes, 384)
            self.assertEqual(notes.shape, (16, 12))
            self.assertEqual(
                {p.name for p in out.glob("*.safetensors")},
                {"notes.safetensors", "flight.safetensors", "start.safetensors"},
            )
            for name in ("start", "flight"):
                model = load_file(out / f"{name}.safetensors")
                self.assertEqual(sum(t.nbytes for t in model.values()), 20500)

    def test_new_teachers_and_fixed_notebooks(self):
        for split, seed, n in (("screen", "41", 83), ("confirm", "201", 25)):
            folder = self.root / split / seed
            rows, inputs, _ = train.plans(
                folder, split == "screen", torch.device("cpu")
            )
            self.assertEqual(inputs.shape, (n, 256, 12))
            for i, row in enumerate(rows):
                k = row["k"]
                self.assertTrue(
                    torch.equal(inputs[i, :k].repeat(256 // k, 1), inputs[i])
                )
                if row["source"] == "real" and row["history"] == "flight":
                    self.assertEqual(rows[i - 1]["history"], "former")
                    self.assertTrue(torch.equal(inputs[i], inputs[i - 1]))


if __name__ == "__main__":
    unittest.main()
