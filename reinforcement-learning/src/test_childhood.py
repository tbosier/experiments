"""CPU checks for information boundaries, rehearsal, and archived runs."""

import itertools
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

import child_agent as ca
import child_confirm
import child_joint
import child_mixed
import child_practice
from child_world import (
    CACHE,
    FERRY,
    LOGIC,
    MARKET,
    MOVE,
    PACK,
    PROBE,
    SWITCH,
    WALK,
    N,
    World,
    maps,
    simulate,
)
from childhood import Suite, rotate, select_trip, setup, train

ROOT = Path(__file__).resolve().parents[1] / "childhood"


def oracle(w, rules, probe):
    ans = torch.zeros_like(w.kinds)
    for i, z in enumerate(w.x.tolist()):
        k = w.kinds[i].item()
        if k == WALK:
            ans[i] = max(range(4), key=lambda j: z[9] * MOVE[j][0] + z[10] * MOVE[j][1])
        elif k == PROBE:
            ans[i] = probe
        elif k == PACK:
            ans[i] = int(z[8] > 0)
        elif k == LOGIC:
            a, b = z[11] > 0, z[12] > 0
            ans[i] = int((not a or b) if z[13] > 0 else (a and b))
        elif k == MARKET:
            ans[i] = int(round(z[16] * 5 + 6) >= round((z[14] + z[15]) * 2 + 6))
        elif k == CACHE:
            ans[i] = int(z[18 if z[19] > 0 else 17] > 0)
        elif k == SWITCH:
            ans[i] = int(z[20] * z[21] * z[22] > 0)
    result = ans.repeat(len(rules), 1)
    result[:, w.start[FERRY] :] = rules
    return result


class ChildhoodTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.w = World(torch.device("cpu"))
        cls.base, rules, cls.order, cls.rep = setup(cls.w, [41, 42])
        cls.rules = rules[cls.rep]
        cls.suite = Suite(cls.w, cls.rules)

    def test_routes_and_towns_are_balanced(self):
        groups = [set(map(tuple, z)) for z in maps()]
        for a, b in itertools.combinations(groups, 2):
            self.assertFalse(a & b)
        for i, z in enumerate(maps()):
            self.assertTrue(
                (abs(z[:, :2] - z[:, 2:]).sum(1) == (6 if i == 3 else 3)).all()
            )
        for block in self.order.view(-1, N, N):
            self.assertTrue(
                torch.equal(block.sort(0).values, torch.arange(N)[:, None].expand(N, N))
            )
            self.assertTrue((block.sort(1).values == torch.arange(N)).all())
        idx = rotate(self.order[:, 4])
        self.assertTrue(
            torch.equal(
                select_trip(self.suite.test, idx).expected,
                self.suite.test.expected[idx],
            )
        )

    def test_all_quests_solvable_from_observations_and_learned_ferry_bits(self):
        for probe in (0, 1):
            p = oracle(self.w, self.rules, probe)
            for trips in (self.suite.test, self.suite.long, *self.suite.lessons):
                self.assertTrue((simulate(self.w, trips, p)[0] == 1).all())
            p[:, self.w.start[FERRY] :] ^= 1
            self.assertTrue((simulate(self.w, self.suite.test, p)[0] == 0).all())
            self.assertTrue((simulate(self.w, self.suite.long, p)[0] == 1).all())

    def test_hidden_rule_changes_no_observations(self):
        args = (self.suite.tasks, 1 - self.rules, ca.TEST, self.w.generator(21316), 2)
        trip = self.w.draw(*args)
        self.assertTrue(torch.equal(trip.scene, self.suite.test.scene))
        self.assertTrue(
            torch.equal(
                trip.expected[:, :, FERRY], 1 - self.suite.test.expected[:, :, FERRY]
            )
        )
        for walk in (True, False):
            tasks = ca.lesson_tasks(len(self.rules), self.w.device, walk)
            d = self.w.draw(tasks, self.rules, tasks.size(1), self.w.generator(34))
            self.assertTrue((d.actions() == 288).all())
            self.assertFalse(d.active[:, :, FERRY].any())

    def test_active_decisions_and_delayed_payoff(self):
        trip = self.suite.test
        p = oracle(self.w, self.rules, 1)
        _, _, r, valid = simulate(self.w, trip, p, record=True)
        self.assertTrue(torch.equal(valid.sum((1, 2)), trip.actions()))
        self.assertEqual(r[~valid].abs().sum().item(), 0.0)
        # Same walk, wrong item. Its missing reward is felt at the destination.
        p[:, self.w.start[PACK] : self.w.start[WALK]] ^= 1
        bad = simulate(self.w, trip, p, record=True)[2]
        torch.testing.assert_close(r[:, 4] - bad[:, 4], trip.active[:, :, PACK].float())

    def test_paired_stopping_and_replay_boundaries(self):
        w = ca.select(self.base, self.rep)
        a = train(self.suite, w, self.order[:, 0], True, cap=1, minimum=1)
        self.assertTrue((a[3] == 1).all())
        self.assertTrue(torch.equal(a[1].sum(1), a[5]))
        t = ca.traces(self.w, a[0], a[1])
        self.assertEqual(t[a[1] == 0].sum().item(), 0.0)
        torch.testing.assert_close(t.sum((1, 2)), torch.ones(len(t)))
        self.assertEqual(t[0, self.w.start[FERRY] :].sum(1).count_nonzero().item(), 2)
        self.assertEqual(sum(child_practice.schedule("late", k) for k in range(16)), 64)
        self.assertEqual(
            sum(child_practice.schedule("replay4", k) for k in range(16)), 64
        )

    def test_joint_rule_holdout(self):
        table, fit, held = child_joint.pairs(self.w)
        self.assertEqual(len(set(map(tuple, table))), len(table))
        both = child_joint.joint(self.w, "and")
        xor = child_joint.joint(self.w, "xor")
        for k, (a, b) in enumerate(zip(fit, held, strict=True)):
            self.assertFalse(set(a) & set(b))
            self.assertTrue((both.labels[a + b] == (k == 3)).all())
            self.assertTrue((xor.labels[a + b] == (k in (1, 2))).all())
        self.assertTrue(torch.equal(both.x, xor.x))
        torch.testing.assert_close(both.weights.sum(0), torch.ones(4))

    def test_same_town_trips_and_action_budget(self):
        lengths = np.array([7 + int(4 in panels) for panels in child_mixed.TOWNS])
        for seed in (1201, 1224, 1301):
            towns, mixed, grouped, order = child_mixed.schedule(seed)
            self.assertEqual(len(mixed), child_mixed.EXTRA)
            for batch in mixed:
                self.assertEqual(set(towns[batch]), set(range(N)))
                np.testing.assert_array_equal(towns[batch[::2]], towns[batch[1::2]])
                np.testing.assert_array_equal(batch[::2] % 2, 0)
            for i, batch in enumerate(grouped):
                self.assertEqual(len(batch), ca.LANES)
                np.testing.assert_array_equal(towns[batch], order[i // 2])
            shared = np.concatenate(mixed[: child_mixed.SHARED])
            np.testing.assert_array_equal(shared, np.sort(np.concatenate(grouped)))
            np.testing.assert_array_equal(np.bincount(towns[shared]), 192)
            self.assertEqual(lengths[towns[shared]].sum(), 14592)
            full = np.concatenate(mixed[: child_mixed.MATCH])
            self.assertEqual(lengths[towns[full]].sum(), 19200)
            self.assertEqual(14592 + child_mixed.LESSONS * 288, child_mixed.BUDGET)

    def test_mixed_actor_sizes_and_saved_costs(self):
        large = ca.initial([1], self.w.device, child_mixed.WIDE)
        self.assertEqual(ca.bytes_per_agent(large), 301804)
        self.assertEqual(ca.bytes_per_agent(self.base), 30224)
        self.assertEqual(self.w.x.size(0) * 4 * 4, 7856)
        with np.load(ROOT / "mixed" / "1201.npz") as trial:
            for m in child_mixed.METHODS:
                size = ca.bytes_per_agent(large if m == "wide" else self.base)
                self.assertEqual(trial[m + "_parameters"] * 4, size)
                step = trial[m + "_steps"].item()
                self.assertEqual(trial[m + "_actions"][step - 1], child_mixed.BUDGET)
                self.assertEqual(trial[m + "_test"].shape, (N,))
                self.assertEqual(trial[m + "_offline"], 160 if m == "sleep" else 0)

    def test_saved_student_needs_no_library(self):
        out = ROOT / "confirm"
        net = load_file(out / "integrated.safetensors")
        self.assertEqual(ca.bytes_per_agent(net), 30224)
        self.assertEqual(len(net["w0"]), len(child_confirm.SEEDS))
        # Use the archived GPU runs' ferry identities and labels, with fresh CPU routes.
        sched = np.load(out / "schedule.npz")
        rules = torch.tensor(sched["rules"])
        order = torch.tensor(sched["order"])
        suite = Suite(self.w, rules.repeat_interleave(N, dim=0))
        expanded = {k: v.repeat_interleave(N, dim=0) for k, v in net.items()}
        fresh = suite.retention(expanded, order)[::N]
        expected = np.load(out / "replay.npz")["retention"][::N, -1]
        self.assertLess(abs(fresh.mean().item() - expected.mean()), 0.02)


if __name__ == "__main__":
    unittest.main()
