import itertools
import math
import random
import unittest

from hpsi.mixture_of_depths import MoDError, plan_mod, verify_entry


def layers_from(score_rows, lo=0, hi=None):
    return [
        {
            "layer_id": f"L{j}",
            "router_scores": list(row),
            "min_keep": lo,
            "max_keep": len(row) if hi is None else hi,
        }
        for j, row in enumerate(score_rows)
    ]


class TestMoD(unittest.TestCase):
    def test_opt_in_strict(self):
        layers = layers_from([[1.0, 2.0]])
        for bad in (False, 1, "yes", None):
            with self.assertRaises(MoDError):
                plan_mod(layers, 1, enabled=bad)
        self.assertEqual(plan_mod(layers, 1, enabled=True)["total_kept"], 1)

    def test_dp_matches_brute_force(self):
        rng = random.Random(83)
        for _ in range(40):
            n_layers, n_tok = rng.randint(1, 5), rng.randint(1, 8)
            rows = [[round(rng.random() * 3, 3) for _ in range(n_tok)]
                    for _ in range(n_layers)]
            layers = layers_from(rows, lo=rng.randint(0, 1))
            lo = sum(l["min_keep"] for l in layers)
            hi = sum(l["max_keep"] for l in layers)
            budget = rng.randint(lo, hi)
            plan = plan_mod(layers, budget, enabled=True)
            prefixes = []
            for row in rows:
                s = sorted(row, reverse=True)
                prefixes.append([0.0] + [math.fsum(s[:k]) for k in range(1, n_tok + 1)])
            best = max(
                math.fsum(prefixes[j][k] for j, k in enumerate(ks))
                for ks in itertools.product(
                    *[range(l["min_keep"], l["max_keep"] + 1) for l in layers])
                if sum(ks) <= budget
            )
            self.assertAlmostEqual(plan["retained_score"], best, places=9)
            self.assertLessEqual(plan["total_kept"], budget)
            self.assertGreaterEqual(
                plan["retained_score"] + 1e-9,
                plan["uniform_baseline"]["retained_score"])

    def test_selected_indices_topk_tie_by_index(self):
        plan = plan_mod(layers_from([[5.0, 5.0, 1.0, 5.0]]), 2, enabled=True)
        self.assertEqual(plan["layers"][0]["selected_indices"], [0, 1])
        self.assertEqual(plan["layers"][0]["bypass_count"], 2)

    def test_concentrated_layer_gets_budget(self):
        # Layer 0 scores dwarf layer 1: DP spends there first.
        plan = plan_mod(layers_from([[100.0, 90.0, 80.0], [1.0, 1.0, 1.0]]),
                        3, enabled=True)
        self.assertEqual([l["keep"] for l in plan["layers"]], [3, 0])

    def test_uniform_scores_no_gain_over_baseline(self):
        # Honest negative: flat scores -> DP cannot beat uniform spread.
        plan = plan_mod(layers_from([[1.0] * 8] * 4), 16, enabled=True)
        self.assertAlmostEqual(plan["retained_score"],
                               plan["uniform_baseline"]["retained_score"])
        self.assertAlmostEqual(plan["retained_fraction"], 0.5)
        self.assertAlmostEqual(plan["compute_fraction"], 0.5)

    def test_budget_extremes_and_min_keep(self):
        layers = layers_from([[3.0, 2.0, 1.0], [1.0, 1.0, 1.0]], lo=1)
        plan = plan_mod(layers, 2, enabled=True)
        self.assertEqual([l["keep"] for l in plan["layers"]], [1, 1])
        full = plan_mod(layers, 6, enabled=True)
        self.assertEqual(full["retained_fraction"], 1.0)
        self.assertEqual(full["compute_fraction"], 1.0)

    def test_zero_scores_prefers_fewer_kept(self):
        plan = plan_mod(layers_from([[0.0, 0.0], [0.0, 0.0]]), 4, enabled=True)
        self.assertEqual(plan["total_kept"], 0)
        self.assertEqual(plan["retained_fraction"], 1.0)  # defined, no div0

    def test_validation_fail_closed(self):
        good = layers_from([[1.0, 2.0], [3.0, 4.0]])
        cases = [
            ([], 0), (good, 99), (good, -1), (good, True), (good, 1.5),
            (layers_from([[1.0, float("nan")]]), 1),
            (layers_from([[1.0, float("inf")]]), 1),
            (layers_from([[1.0, -0.5]]), 1),
            (layers_from([[1.0, True]]), 1),
            (layers_from([[1.0, 2.0], [1.0]]), 1),          # ragged sequence
            ([dict(good[0], extra=1)], 1),                    # extra key
            ([{k: v for k, v in good[0].items() if k != "min_keep"}], 1),
            ([dict(good[0]), dict(good[0])], 2),              # duplicate id
            ([dict(good[0], min_keep=2, max_keep=1)], 2),
            ([dict(good[0], max_keep=3)], 2),
            ([dict(good[0], layer_id="")], 1),
            (layers_from([[1.0]] * 65), 10),                  # too many layers
        ]
        for layers, budget in cases:
            with self.assertRaises(MoDError, msg=f"{layers} budget={budget}"):
                plan_mod(layers, budget, enabled=True)

    def test_verify_entry_tamper(self):
        layers = layers_from([[3.0, 1.0], [2.0, 2.0]])
        plan = plan_mod(layers, 2, enabled=True)
        self.assertTrue(verify_entry(plan, layers, 2, enabled=True))
        for mutate in (
            lambda p: p.update(downloaded_bytes=1),
            lambda p: p.update(shadow=False),
            lambda p: p["layers"][0].update(keep=0),
            lambda p: p.update(retained_fraction=0.99),
        ):
            import copy
            bad = copy.deepcopy(plan)
            mutate(bad)
            with self.assertRaises(MoDError):
                verify_entry(bad, layers, 2, enabled=True)


if __name__ == "__main__":
    unittest.main()
