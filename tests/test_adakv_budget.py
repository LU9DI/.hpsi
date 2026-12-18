"""Tests for hpsi_adakv_budget (stdlib unittest, synthetic only)."""

import copy
import itertools
import unittest

from hpsi.adakv_budget import AdaKVError, plan_budget, validate_entry


def head(head_id, gains):
    return {"head_id": head_id, "marginal_gains": gains}


class TestPlanBudget(unittest.TestCase):
    def test_concentrated_head_releases_budget(self):
        heads = [head("local", [0.9, 0.05, 0.03, 0.02]),
                 head("diffuse", [0.25, 0.25, 0.25, 0.25])]
        plan = plan_budget(heads, 4, enabled=True)
        tokens = {a["head_id"]: a["tokens"] for a in plan["allocations"]}
        # greedy by marginal: 0.9(local), 0.25, 0.25, 0.25 (diffuse)
        self.assertEqual(tokens, {"local": 1, "diffuse": 3})
        self.assertAlmostEqual(plan["retained_mass_adaptive"], (0.9 + 0.75) / 2)
        self.assertAlmostEqual(plan["retained_mass_uniform"], (0.95 + 0.5) / 2)
        self.assertGreater(plan["gain_vs_uniform"], 0.09)
        self.assertEqual(plan["downloaded_bytes"], 0)
        self.assertTrue(plan["shadow"])
        self.assertFalse(plan["quality_claim"])

    def test_optimal_vs_brute_force(self):
        heads = [head("a", [0.5, 0.3, 0.1, 0.05]),
                 head("b", [0.4, 0.2, 0.2, 0.1]),
                 head("c", [0.34, 0.33, 0.2, 0.05])]
        gains = [h["marginal_gains"] for h in heads]
        for budget in range(0, 13):
            for floor in (0, 1):
                if budget < 3 * floor:
                    continue
                plan = plan_budget(heads, budget, min_per_head=floor,
                                   enabled=True)
                best = max(
                    sum(sum(gains[i][:a[i]]) for i in range(3))
                    for a in itertools.product(range(floor, 5), repeat=3)
                    if sum(a) == min(budget, 12))
                self.assertAlmostEqual(
                    plan["retained_mass_adaptive"] * 3, best, places=9)

    def test_floor_and_certificate(self):
        heads = [head("a", [0.9, 0.1]), head("b", [0.6, 0.4])]
        plan = plan_budget(heads, 3, min_per_head=1, enabled=True)
        self.assertTrue(all(a["tokens"] >= 1 for a in plan["allocations"]))
        self.assertIsNotNone(plan["marginal_threshold"])
        self.assertIsNotNone(plan["next_marginal_max"])
        self.assertGreaterEqual(plan["marginal_threshold"] + 1e-12,
                                plan["next_marginal_max"])

    def test_budget_edges(self):
        heads = [head("a", [0.7, 0.3]), head("b", [0.5, 0.5])]
        zero = plan_budget(heads, 0, enabled=True)
        self.assertEqual(zero["allocated_tokens"], 0)
        self.assertEqual(zero["retained_mass_adaptive"], 0.0)
        self.assertIsNone(zero["marginal_threshold"])
        self.assertAlmostEqual(zero["next_marginal_max"], 0.7)
        over = plan_budget(heads, 99, enabled=True)
        self.assertEqual(over["allocated_tokens"], 4)
        self.assertEqual(over["unused_budget"], 95)
        self.assertIsNone(over["next_marginal_max"])
        self.assertAlmostEqual(over["retained_mass_adaptive"], 1.0)

    def test_deterministic_ties(self):
        heads = [head(f"h{i}", [0.5, 0.5]) for i in range(4)]
        first = plan_budget(heads, 5, enabled=True)
        second = plan_budget(heads, 5, enabled=True)
        self.assertEqual(first, second)
        self.assertEqual([a["tokens"] for a in first["allocations"]],
                         [2, 1, 1, 1])

    def test_opt_in_strict(self):
        heads = [head("a", [1.0])]
        for bad in (False, 1, "yes", None):
            with self.assertRaises(AdaKVError):
                plan_budget(heads, 1, enabled=bad)
        with self.assertRaises(AdaKVError):
            validate_entry({}, enabled=1)

    def test_invalid_inputs_fail_closed(self):
        good = [head("a", [0.6, 0.4]), head("b", [0.5, 0.5])]
        bad_calls = [
            ([], 1, {}),
            ("nope", 1, {}),
            (good, -1, {}),
            (good, 1.5, {}),
            (good, True, {}),
            (good, 1, {"min_per_head": -1}),
            (good, 1, {"min_per_head": 1}),          # floor not covered
            (good, 4, {"min_per_head": 3}),          # floor above capacity
            ([head("a", [0.6, 0.4]), head("a", [0.5])], 1, {}),  # dup id
            ([head("", [0.5])], 1, {}),
            ([{"head_id": "a"}], 1, {}),
            ([{"head_id": "a", "marginal_gains": [0.5], "x": 1}], 1, {}),
            ([head("a", [])], 1, {}),
            ([head("a", [0.1, 0.9])], 1, {}),        # not non-increasing
            ([head("a", [0.8, 0.8])], 1, {}),        # mass > 1
            ([head("a", [float("nan")])], 1, {}),
            ([head("a", [float("inf")])], 1, {}),
            ([head("a", [-0.1])], 1, {}),
            ([head("a", [True])], 1, {}),
            ([head("a", [1.5])], 1, {}),
            ([head(f"h{i}", [0.5]) for i in range(513)], 1, {}),
            ([head("a", [0.0] * 4097)], 1, {}),
        ]
        for heads, budget, kw in bad_calls:
            with self.assertRaises(AdaKVError, msg=f"{heads!r} {budget} {kw}"):
                plan_budget(heads, budget, enabled=True, **kw)

    def test_validate_entry_rejects_corruption(self):
        plan = plan_budget([head("a", [0.9, 0.1]), head("b", [0.5, 0.5])],
                           3, enabled=True)
        self.assertTrue(validate_entry(plan, enabled=True))
        mutations = [
            lambda e: e.update(kind="other"),
            lambda e: e.update(shadow=False),
            lambda e: e.update(quality_claim=True),
            lambda e: e.update(downloaded_bytes=1),
            lambda e: e.update(allocated_tokens=99),
            lambda e: e.update(unused_budget=5),
            lambda e: e.update(gain_vs_uniform=-0.5),
            lambda e: e.update(next_marginal_max=0.99),
            lambda e: e["allocations"][0].update(tokens=0),
            lambda e: e["allocations"][0].update(retained_mass=0.1),
            lambda e: e.update(uniform_tokens=[2, 0]),
            lambda e: e.pop("kind"),
            lambda e: e.update(extra=1),
        ]
        for mutate in mutations:
            entry = copy.deepcopy(plan)
            mutate(entry)
            with self.assertRaises(AdaKVError):
                validate_entry(entry, enabled=True)


if __name__ == "__main__":
    unittest.main()
