import copy
import math
import unittest

from hpsi.cross_layer_kv import (
    bytes_accounting,
    plan_cross_layer_kv,
    reconstruct_layer,
)


def layer(k, v=None):
    return (k, k if v is None else v)


def as_lists(kv):
    return [[list(row) for row in mat] for mat in kv]


class CrossLayerKVTest(unittest.TestCase):
    def test_opt_in_strict(self):
        layers = [layer([[1.0]]), layer([[1.0]])]
        for bad in (False, None, 1, "yes"):
            with self.assertRaises(ValueError):
                plan_cross_layer_kv(layers, enabled=bad)

    def test_identical_layers_share_at_zero_budget(self):
        layers = [layer([[1.0, 2.0], [3.0, 4.0]])] * 2
        plan = plan_cross_layer_kv(layers, enabled=True)
        self.assertEqual(plan.shared_pairs, ((0, 1),))
        self.assertEqual(plan.certificates, (0.0, 0.0))
        self.assertEqual(plan.stored_ratio, 0.5)
        self.assertEqual(as_lists(reconstruct_layer(plan, 1)), as_lists(layers[1]))

    def test_near_layers_share_with_exact_certificate(self):
        a = layer([[1.0, 0.0], [0.0, 1.0]])
        b = layer([[1.1, 0.0], [0.0, 0.9]])
        plan = plan_cross_layer_kv([a, b], enabled=True, max_rel_error=0.1)
        self.assertEqual(plan.shared_pairs, ((0, 1),))
        # Recompute certificate independently from the stored copy.
        stored = reconstruct_layer(plan, 0)
        for orig, cert in ((a, plan.certificates[0]), (b, plan.certificates[1])):
            num = den = 0.0
            for sm, om in zip(stored, orig):
                for sr, orow in zip(sm, om):
                    for s, o in zip(sr, orow):
                        num += (s - o) ** 2
                        den += o * o
            self.assertAlmostEqual(cert, math.sqrt(num / den), places=12)
            self.assertLessEqual(cert, 0.1)
        self.assertEqual(stored[0][0][0], 1.05)  # element-wise mean

    def test_uncorrelated_layers_refused(self):
        a = layer([[1.0, 0.0], [0.0, 0.0]])
        b = layer([[0.0, 0.0], [0.0, 1.0]])
        plan = plan_cross_layer_kv([a, b], enabled=True, max_rel_error=0.1)
        self.assertEqual(plan.shared_pairs, ())
        self.assertEqual(plan.stored_ratio, 1.0)
        self.assertEqual(as_lists(reconstruct_layer(plan, 0)), as_lists(a))
        self.assertEqual(as_lists(reconstruct_layer(plan, 1)), as_lists(b))

    def test_budget_boundary_is_inclusive_and_fail_closed(self):
        a = layer([[2.0]])
        b = layer([[0.0]])
        # merged=1: err_a=|1-2|/sqrt(2*4)... K and V both counted.
        plan = plan_cross_layer_kv([a, b], enabled=True, max_rel_error=0.5)
        # err_b is inf (zero original, nonzero merged) -> refused.
        self.assertEqual(plan.shared_pairs, ())

    def test_both_zero_layers_share(self):
        z = layer([[0.0, 0.0]])
        plan = plan_cross_layer_kv([z, z], enabled=True)
        self.assertEqual(plan.shared_pairs, ((0, 1),))
        self.assertEqual(plan.certificates, (0.0, 0.0))

    def test_odd_layer_count_leftover_verbatim(self):
        a = layer([[1.0]])
        plan = plan_cross_layer_kv([a, a, a], enabled=True)
        self.assertEqual(plan.shared_pairs, ((0, 1),))
        self.assertEqual(len(plan.stored), 2)
        self.assertEqual(plan.assignments, (0, 0, 1))

    def test_nonadjacent_similarity_not_paired(self):
        a, b = layer([[1.0]]), layer([[-1.0]])
        plan = plan_cross_layer_kv([a, b, a], enabled=True, max_rel_error=0.1)
        self.assertEqual(plan.shared_pairs, ())
        self.assertEqual(plan.stored_ratio, 1.0)

    def test_greedy_retries_after_refusal(self):
        a, b = layer([[1.0]]), layer([[-1.0]])
        plan = plan_cross_layer_kv([a, b, b], enabled=True)
        self.assertEqual(plan.shared_pairs, ((1, 2),))
        self.assertEqual(plan.assignments, (0, 1, 1))

    def test_k_and_v_both_counted(self):
        # K identical, V opposite: combined error must refuse sharing.
        a = ([[1.0]], [[1.0]])
        b = ([[1.0]], [[-1.0]])
        plan = plan_cross_layer_kv([a, b], enabled=True, max_rel_error=0.1)
        self.assertEqual(plan.shared_pairs, ())

    def test_invalid_inputs_fail_closed(self):
        good = layer([[1.0]])
        cases = [
            ([], {}),
            ([good, layer([[1.0, 2.0]])], {}),          # shape mismatch
            ([layer([[float("nan")]])], {}),
            ([layer([[float("inf")]])], {}),
            ([layer([[True]])], {}),
            ([layer([[1.0], [1.0, 2.0]])], {}),         # ragged
            ([([[1.0]],)], {}),                          # not a pair
            ([good], {"max_rel_error": -0.1}),
            ([good], {"max_rel_error": 1.1}),
            ([good], {"max_rel_error": float("nan")}),
            ([good], {"max_rel_error": True}),
            ("nope", {}),
        ]
        for layers, kw in cases:
            with self.assertRaises((TypeError, ValueError), msg=repr(layers)):
                plan_cross_layer_kv(layers, enabled=True, **kw)

    def test_input_not_mutated_and_reconstruct_is_copy(self):
        layers = [layer([[1.0, 2.0]]), layer([[1.0, 2.0]])]
        snapshot = copy.deepcopy(layers)
        plan = plan_cross_layer_kv(layers, enabled=True)
        self.assertEqual(layers, snapshot)
        out = reconstruct_layer(plan, 0)
        self.assertEqual(as_lists(out), as_lists(layers[0]))
        self.assertIsNot(out[0], plan.stored[0][0])

    def test_reconstruct_index_validation(self):
        plan = plan_cross_layer_kv([layer([[1.0]])], enabled=True)
        for bad in (-1, 1, True, 0.0, "0"):
            with self.assertRaises((TypeError, ValueError)):
                reconstruct_layer(plan, bad)
        with self.assertRaises(TypeError):
            reconstruct_layer(object(), 0)

    def test_bytes_accounting(self):
        a = layer([[1.0, 2.0]])
        plan = plan_cross_layer_kv([a, a], enabled=True)
        self.assertEqual(bytes_accounting(plan), (16, 8))
        self.assertEqual(bytes_accounting(plan, bytes_per_element=1), (8, 4))
        for bad in (0, 9, True, 2.0):
            with self.assertRaises((TypeError, ValueError)):
                bytes_accounting(plan, bytes_per_element=bad)

    def test_deterministic(self):
        layers = [layer([[float(i), 1.0]]) for i in range(6)]
        p1 = plan_cross_layer_kv(layers, enabled=True, max_rel_error=0.9)
        p2 = plan_cross_layer_kv(layers, enabled=True, max_rel_error=0.9)
        self.assertEqual(p1, p2)


if __name__ == "__main__":
    unittest.main()
