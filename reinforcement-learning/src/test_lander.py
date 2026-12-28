import unittest

import numpy as np
import torch

from lander_drills import Lesson, arithmetic, fuse
from lander_ppo import PPO, advantages, model


class LanderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_fusion_preserves_specialist_logit_differences(self):
        torch.manual_seed(169)
        left = model(32, 3)
        main = model(32, 2)
        both = fuse(
            model(64, 4), [(left, {"logit_scale": 0.8}), (main, {"logit_scale": 0.7})]
        )
        states = torch.randn(33, 8)
        steer = left(states)
        vertical = main(states)
        q = both(states)
        torch.testing.assert_close(q[:, 0], torch.zeros(33))
        torch.testing.assert_close(q[:, [1, 3]], 0.8 * (steer[:, 1:] - steer[:, :1]))
        torch.testing.assert_close(q[:, 2], 0.7 * (vertical[:, 1] - vertical[:, 0]))

    def test_no_cross_episode_advantage_leak(self):
        rewards = np.array([[1.0], [2.0], [3.0], [4.0]], np.float32)
        values = np.ones_like(rewards)
        done = np.array([[False], [True], [True], [False]])
        result = advantages(rewards, values, done, np.array([10]), 0.5, 1.0)
        np.testing.assert_allclose(result.ravel(), [1, 1, 2, 8])

    def test_rewards_are_restricted(self):
        f = arithmetic("clip(2*(abs(vy)-abs(nvy)), -1, 1)")
        np.testing.assert_array_equal(
            f({"vy": np.array([0, 1]), "nvy": np.array([-1, 0])}), [-1, 1]
        )
        for bad in [
            "v[2]",
            "__import__('os')",
            "x.real",
            "3**5",
            "raw_action",
            "abs(1,2)",
        ]:
            with self.assertRaises(ValueError):
                arithmetic(bad)

    def test_drill_directions_and_ppo_update(self):
        torch.manual_seed(144)
        spec = {
            "inputs": ["w", "a", "vx", "vy", "x", "y"],
            "x": 0.5,
            "vx": 0.4,
            "a": 0.1,
            "w": 0.1,
            "vy_min": -0.3,
            "vy_max": 0.1,
            "y_min": 0.4,
            "y_max": 1.0,
            "reward": "abs(w)-abs(nw)+vy-nvy",
            "logit_scale": 0.7,
        }
        for steering in [True, False]:
            world = Lesson(spec, steering, 1)
            world.state.fill(0)
            world.state[:, 1] = 1
            world.obs = world.state * world.mask
            world.step(np.arange(32) % (3 if steering else 2))
            if steering:
                np.testing.assert_allclose(
                    world.obs[:3, 5], [0, 0.04, -0.04], atol=1e-6
                )
            else:
                np.testing.assert_allclose(world.obs[:2, 3], [-0.026, 0.021], atol=1e-6)
            trainer = PPO(model(32, 3 if steering else 2), model(32, 1), 111)
            before = trainer.actor[0].weight.detach().clone()
            trainer.train(
                trainer.rollout(world, 64, 0.99, 0.95), lr=0.001, entropy=0.01, epochs=1
            )
            self.assertFalse(torch.equal(before, trainer.actor[0].weight))
            self.assertTrue(torch.isfinite(trainer.actor[0].weight).all())


if __name__ == "__main__":
    unittest.main()
