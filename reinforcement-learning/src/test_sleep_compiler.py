import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sleep_baseline import fit_parities
from sleep_compiler import (
    arguments,
    build,
    compile_rules,
    locate_martin,
    parse,
    run_graph,
    run_native,
)
from sleep_preferences import code_size, compiled_labels, pack, unpack
from sleep_propose import ROOT, make_prompt
from sleep_protect import choose
from sleep_repair import calibration, changed, prompt, verify
from sleep_transfer import bind, guarded, remember, specialization, variants, vote

RESULTS = ROOT / "compiler"


class CompilerTests(unittest.TestCase):
    def test_local_cost_guard_keeps_an_imperfect_policy_when_slots_are_full(self):
        recent = np.zeros((3, 2, 10, 3), int)
        recent[:, :, -1, 0] = 1
        recent[:, 0, :9, 2] = 1
        pattern = np.zeros((2, 10), int)
        old = np.ones((2, 1), bool)
        candidate = ~old
        spec = {
            "min_days": 2,
            "min_incidents": 3,
            "max_clear_percent": 0,
            "rank_by": "net_cost",
        }
        accepted, previous, after = choose(pattern, recent, old, candidate, spec)
        np.testing.assert_array_equal(accepted, [False, True])
        self.assertEqual(previous.sum(), 0)
        self.assertEqual(after.sum(), 8)

    def test_rejects_untrusted_syntax_or_calls(self):
        for src in (
            "f(x) = __import__('os')",
            "f(x)=x or 1",
            "f(x)=x[0]",
            "f(x)=x.real",
            "f(x)=f(x)",
            "f(x)=g(x)\ng(y)=y",
            "f(x,x)=x",
            "f(a)=a\nf(x)=x",
            "f(a)=a\ng(x)=f(x,x)",
            "f(a,b,c,d,e,f,g,h,i)=i",
            "f(x)=2",
            "f(x)=" + "~" * 51 + "x",
        ):
            with self.subTest(source=src), self.assertRaises(ValueError):
                parse(src)

    def test_eliminates_nuisance_and_shares_nodes(self):
        library = parse("f(a,b) = (a & b) | (a & ~b)\ng(x,y)=x\nh(z)=~z")
        graph, audit = compile_rules(library, ["f", "g"])
        self.assertEqual(graph["nodes"], [[0, 0, 1]])
        self.assertEqual(audit["f"]["dead"], ["b"])
        self.assertEqual(set(graph["exports"]), {"f", "g"})
        np.testing.assert_array_equal(
            run_graph(graph, "f", np.arange(4, dtype=np.uint64)), [0, 1, 0, 1]
        )
        for bad in (4, -1, 0.5, True):
            with self.assertRaises(ValueError):
                run_graph(graph, "f", bad)

    def test_bool_operations_and_argument_order(self):
        graph, _ = compile_rules(parse("f(a,b)=~a|b\ng(x,y)=f(y,x)\nh(z)=1"))
        np.testing.assert_array_equal(run_graph(graph, "f", np.arange(4)), [1, 0, 1, 1])
        np.testing.assert_array_equal(run_graph(graph, "g", np.arange(4)), [1, 1, 0, 1])
        np.testing.assert_array_equal(run_graph(graph, "h", np.arange(2)), [1, 1])

    @unittest.skipUnless(
        locate_martin().is_file(), "Martin is optional for portable builds"
    )
    def test_actual_martin_compiles_and_exercises_new_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "trial"
            _, audit = build("f(a,b,c)=(a & ~b) ^ c", path, martin=locate_martin())
            self.assertTrue(audit["native_verified"])
            out = run_native(
                path.with_suffix(".bin"), np.array([[1, 0, 0], [1, 0, 1], [0, 0, 1]])
            )
            np.testing.assert_array_equal(out["f"], [1, 0, 1])
            with self.assertRaises(ValueError):
                build("f(x)=x", path)

    def test_binding_respects_signs_and_bit_order(self):
        expected = arguments(8)
        choices, bindings = variants(expected[:, 0])
        self.assertEqual(len(choices), 16)
        self.assertEqual(len(set(map(bytes, choices))), 16)
        for label, p in zip(choices, bindings, strict=True):
            src = "w0(x0,x1,x2,x3,x4,x5,x6,x7)=x0\n" + specialization("z", p)
            np.testing.assert_array_equal(parse(src)["z"].outputs, label)
        best, ties = bind(
            choices.astype(float), 2 * (~expected[:, 7]).astype(float)[None] - 1
        )
        np.testing.assert_array_equal(choices[best[0]], ~expected[:, 7])
        self.assertEqual(ties[0], 1)
        with self.assertRaises(ValueError):
            variants(expected[:, 0], limit=2)

    def test_distinct_site_vote_and_validation(self):
        pattern = np.zeros((1, 4), dtype=int)
        days = np.array([[[0, 0, 20], [1, 0, 0], [1, 0, 0], [0, 0, 0]]])
        self.assertEqual(vote(pattern, days)[0, 0], -1)
        valid = np.zeros_like(days)
        yes = np.ones((1, 256), bool)
        valid[0, 0, 2] = 500
        self.assertFalse(guarded(pattern, days, valid, yes, np.array([1]))[0])
        valid[0, 3, 0] = 1
        self.assertFalse(guarded(pattern, days, valid, yes, np.array([1]))[0])
        valid[0, 3, 2] = 1
        self.assertTrue(guarded(pattern, days, valid, yes, np.array([1]))[0])
        self.assertFalse(guarded(pattern, days, valid, yes, np.array([2]))[0])

    def test_exception_selection(self):
        pattern = np.array([[0, 0, 0, 1, 0]])
        net = np.array([[False, True]])
        days = np.zeros((3, 1, 5, 3), dtype=int)
        days[0, 0, :, 2] = [3, 1, 4, 3, 8]
        days[1, 0, :, 2] = [1, 2, 0, 6, 7]
        days[1, 0, 4, 0] = 1
        settings = {
            "min_days": 2,
            "min_incidents": 3,
            "max_clear_percent": 0,
            "rank_by": "net_cost",
        }
        np.testing.assert_array_equal(
            remember(pattern, days, net, settings, 1), [[1, 0, 0, 0, 0]]
        )
        np.testing.assert_array_equal(
            remember(pattern, days, net, settings, 5), [[1, 1, 0, 0, 0]]
        )
        self.assertFalse(remember(pattern, days, net, settings, 0).any())

    def test_original_prompts_and_repaired_adapter(self):
        self.assertEqual(make_prompt(), (RESULTS / "experience.txt").read_text())
        first = json.loads((RESULTS / "astra.json").read_text())["proposal"]["source"]
        second = json.loads((RESULTS / "adapter.json").read_text())["proposal"][
            "source"
        ]
        self.assertEqual(prompt(first), (RESULTS / "calibration.txt").read_text())
        recovered = verify(first + "\n" + second)
        train, valid = calibration()
        self.assertTrue(set(train).isdisjoint(valid))
        np.testing.assert_array_equal(
            recovered[changed(np.arange(256))], np.arange(256)
        )
        np.testing.assert_array_equal(fit_parities(changed(train), train), recovered)

    def test_lossless_choice_order_with_ties(self):
        graph = json.loads((RESULTS / "library.graph.json").read_text())
        labels = compiled_labels(graph)
        np.testing.assert_array_equal(labels[3], [1, 1, 0, 1])
        self.assertEqual(code_size(labels), 2)
        rng = np.random.default_rng(229)
        for _ in range(50):
            q = labels.astype(float) * 0.6 + rng.integers(4, size=(4, 4)) * 0.1
            actual = unpack(labels, pack(labels, q))

            def compare(x):
                return np.sign(x[:, :, None] - x[:, None, :])

            np.testing.assert_array_equal(compare(q), compare(actual))
        with self.assertRaises(ValueError):
            pack(labels, 1 - q)
        with self.assertRaises(ValueError):
            unpack(labels, b"\\xff\\xff")


if __name__ == "__main__":
    unittest.main()
