import itertools
import random
import unittest

from hpsi.offload_pin_planner import (
    OffloadPinError, layer_stalls, plan_pin_set, validate_plan_entry)

U = 1048576


def layers(specs):
    return [{"layer_id": f"L{i}", "bytes": b * U, "compute_us": c}
            for i, (b, c) in enumerate(specs)]


class TestPinPlanner(unittest.TestCase):
    def test_optimal_vs_brute_force(self):
        rng = random.Random(81)
        for _ in range(60):
            n = rng.randint(1, 10)
            ls = layers([(rng.randint(1, 40), rng.uniform(0, 500))
                         for _ in range(n)])
            budget = rng.randint(0, 120) * U
            bw = rng.uniform(100, 5000)
            w = rng.randint(0, n - 1)
            plan = plan_pin_set(ls, budget, bw, w, U, enabled=True)
            stalls = layer_stalls(ls, bw, w)
            best = min(
                sum(stalls[i] for i in range(n) if i not in combo)
                for r in range(n + 1)
                for combo in itertools.combinations(range(n), r)
                if sum(ls[i]["bytes"] for i in combo) <= budget)
            self.assertAlmostEqual(plan["stall_us_per_token"], best, places=6)
            self.assertLessEqual(plan["pinned_bytes"], budget)
            self.assertTrue(validate_plan_entry(plan, ls, budget, bw, w, U))

    def test_beats_contiguous_prefix_when_heterogeneous(self):
        # Small early layers, one huge slow-transfer layer later.
        ls = layers([(10, 100.0)] * 4 + [(200, 100.0)] + [(10, 100.0)] * 3)
        plan = plan_pin_set(ls, 210 * U, 1000.0, 1, U, enabled=True)
        self.assertIn("L4", plan["pinned_layer_ids"])
        self.assertLess(plan["stall_us_per_token"],
                        plan["baseline_stall_us"]["contiguous_prefix"])

    def test_zero_budget_and_full_budget(self):
        ls = layers([(10, 50.0), (20, 50.0), (30, 50.0)])
        p0 = plan_pin_set(ls, 0, 1000.0, 1, U, enabled=True)
        self.assertEqual(p0["pinned_layer_ids"], [])
        self.assertEqual(p0["stall_us_per_token"],
                         p0["baseline_stall_us"]["pin_none"])
        pfull = plan_pin_set(ls, 60 * U, 1000.0, 1, U, enabled=True)
        self.assertEqual(pfull["stall_us_per_token"], 0.0)
        self.assertEqual(len(pfull["pinned_layer_ids"]), 3)

    def test_fast_bus_or_slow_compute_no_gain(self):
        ls = layers([(100, 10000.0)] * 4)
        plan = plan_pin_set(ls, 100 * U, 10 ** 9, 1, U, enabled=True)
        self.assertEqual(plan["stall_us_per_token"], 0.0)
        self.assertEqual(plan["baseline_stall_us"]["pin_none"], 0.0)
        self.assertEqual(plan["pinned_layer_ids"], [])  # tie: save VRAM

    def test_prefetch_window_hides_transfer(self):
        ls = layers([(100, 200.0)] * 8)
        bw = U * 100 / 500.0  # 500us transfer per layer
        s1 = layer_stalls(ls, bw, 1)
        s3 = layer_stalls(ls, bw, 3)
        self.assertTrue(all(abs(s - 300.0) < 1e-6 for s in s1))
        self.assertTrue(all(s == 0.0 for s in s3))

    def test_opt_in_strict(self):
        ls = layers([(10, 1.0)])
        for bad in (False, 1, "yes", None):
            with self.assertRaises(OffloadPinError):
                plan_pin_set(ls, U, 1000.0, 0, U, enabled=bad)

    def test_invalid_inputs_fail_closed(self):
        ls = layers([(10, 1.0), (20, 2.0)])
        cases = [
            ([], 0, 1000.0, 0, U),
            (ls, -1, 1000.0, 0, U),
            (ls, True, 1000.0, 0, U),
            (ls, 0, 0.0, 0, U),
            (ls, 0, float("nan"), 0, U),
            (ls, 0, float("inf"), 0, U),
            (ls, 0, 1000.0, -1, U),
            (ls, 0, 1000.0, 2, U),          # window >= n
            (ls, 0, 1000.0, 0, 0),
            (ls, 300000 * U, 1000.0, 0, U),  # capacity units over cap
            ([{"layer_id": "A", "bytes": 10, "compute_us": 1.0}],
             0, 1000.0, 0, U),               # bytes not multiple of unit
            ([{"layer_id": "A", "bytes": 10 * U, "compute_us": -1.0}],
             0, 1000.0, 0, U),
            ([{"layer_id": "A", "bytes": 10 * U, "compute_us": True}],
             0, 1000.0, 0, U),
            ([{"layer_id": "A", "bytes": 10 * U, "compute_us": 1.0},
              {"layer_id": "A", "bytes": 10 * U, "compute_us": 1.0}],
             0, 1000.0, 0, U),               # duplicate id
            ([{"layer_id": "", "bytes": 10 * U, "compute_us": 1.0}],
             0, 1000.0, 0, U),
            ([{"layer_id": "A", "bytes": 10 * U}], 0, 1000.0, 0, U),
            ([{"layer_id": "A", "bytes": 10 * U, "compute_us": 1.0,
               "extra": 1}], 0, 1000.0, 0, U),
            ([{"layer_id": "A", "bytes": 0, "compute_us": 1.0}],
             0, 1000.0, 0, U),
        ]
        for args in cases:
            with self.assertRaises(OffloadPinError, msg=str(args)):
                plan_pin_set(*args, enabled=True)

    def test_corrupt_entry_rejected(self):
        ls = layers([(10, 10.0), (50, 10.0), (10, 10.0)])
        plan = plan_pin_set(ls, 50 * U, 1000.0, 1, U, enabled=True)
        mutations = [
            {"kind": "x"}, {"shadow": False}, {"downloaded_bytes": 1},
            {"pinned_bytes": 1}, {"unused_budget_bytes": 1},
            {"stall_us_per_token": 0.0}, {"total_compute_us": 0.0},
            {"pinned_layer_ids": ["ZZ"]},
            {"pinned_layer_ids": ["L0", "L0"]},
            {"baseline_stall_us": {"pin_none": 0.0,
                                   "contiguous_prefix": 0.0,
                                   "largest_first": 0.0}},
        ]
        for m in mutations:
            bad = dict(plan, **m)
            with self.assertRaises(OffloadPinError, msg=str(m)):
                validate_plan_entry(bad, ls, 50 * U, 1000.0, 1, U)


if __name__ == "__main__":
    unittest.main()
