"""Checks for isolated controls, transfer weights and saved LunarLander trials."""

import json
import unittest

import numpy as np
import torch

import lander_drills
import lander_ppo as ll
import lander_return as back
import return_drills as drills
import return_sleep as sleep
from relay_sleep import output, tagged


class ReturnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.device = torch.device("cpu")
        cls.folder = back.ROOT / "lander/return"

    def test_masked_actor_and_reassembly(self):
        p = torch.randn(1, 128, 8)
        for method in ("new_only", "replay"):
            shared = back.memory(method, 41, self.device)
            actor, _ = back.initial(method, 41, self.device)
            torch.testing.assert_close(
                actor(p[0]), output(shared, tagged(p, False))[0, :, :4]
            )
            recovered = back.merge(actor.state_dict(), shared)
            self.assertEqual(sum(w.nbytes for w in recovered.values()), 20500)
            for key, w in shared.items():
                self.assertTrue(torch.equal(recovered[key], w))

    def test_lesson_dynamics_match_reference(self):
        spec = json.loads((back.ROOT / "lander/curriculum.json").read_text())[
            "proposal"
        ]
        for name in drills.LESSONS:
            original = lander_drills.Lesson(
                spec[name], name == "steering", 597, count=128
            )
            action = np.arange(128) % (3 if name == "steering" else 2)
            x, r, done = drills.step(
                torch.tensor(original.state),
                torch.tensor(action),
                name,
                drills.compile_reward(spec[name]),
            )
            expected, finished, _ = original.step(action)
            np.testing.assert_array_equal(finished, done.numpy())
            np.testing.assert_allclose(r.numpy(), expected, atol=1e-5)
            np.testing.assert_allclose(
                x[~done].numpy(), original.state[~finished], atol=1e-6
            )

    def test_new_critic_and_disjoint_starts(self):
        starts = back.VAL + back.CONFIRM + back.TEST + ll.EVAL_SEEDS + ll.FINAL_SEEDS
        self.assertEqual(len(starts), len(set(starts)))
        _, base = back.initial("scratch", 41, self.device)
        for arm in back.ARMS[1:]:
            _, critic = back.initial(arm, 41, self.device)
            for a, b in zip(base.parameters(), critic.parameters(), strict=True):
                self.assertTrue(torch.equal(a, b))

    def test_notes_and_independent_optimizers(self):
        teacher = back.memory("replay", 41, self.device)
        flight = back.memory("new_only", 41, self.device)
        notes = sleep.notebook(teacher, 41, self.device)
        self.assertEqual(sum(v.nbytes for v in notes.values()), 6144)
        batch = sleep.drills(flight, None, notes, 41, 3, self.device)
        self.assertTrue(torch.equal(batch[2][0], batch[2][-1]))
        with self.assertRaises(AssertionError):
            sleep.drills(flight, teacher, notes, 41, 3, self.device)
        learner = sleep.Replay(flight, self.device)
        outs = []
        for _ in range(2):
            learner.restart(flight)
            self.assertEqual(list(learner.run(batch, steps=3)), [3])
            outs.append(learner.net["w0"].detach().clone())
        self.assertTrue(torch.equal(*outs))
        self.assertFalse(torch.equal(outs[0], flight["w0"]))

    def test_saved_pilots_on_box2d(self):
        envs = ll.envs(3)
        try:
            for arm in ("scratch", "skills", "replay"):
                folder = self.folder / f"{arm}-41"
                trial = json.loads((folder / "result.json").read_text())
                selected = (
                    trial["selected"]
                    if trial["selected"] is not None
                    else trial["limit"]
                )
                point = trial["curve"][selected // back.STRIDE]
                actor = back.load_pilot(self.folder, arm, 41, self.device)
                actual = ll.evaluate(actor, envs, back.TEST[:3])
                np.testing.assert_allclose(actual, point["test"][:3], atol=1e-4)
        finally:
            for env in envs:
                env.close()


if __name__ == "__main__":
    unittest.main()
