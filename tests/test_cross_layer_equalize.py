"""Tests for hpsi_cross_layer_equalize. unittest only (pytest absent)."""
import math
import unittest

from hpsi.cross_layer_equalize import (
    EqualizationRefused,
    equalize_pair,
    forward_pair,
)


def lcg_matrix(rows, cols, seed=12345, lo=-1.0, hi=1.0):
    state = seed
    out = []
    for _ in range(rows):
        row = []
        for _ in range(cols):
            state = (1103515245 * state + 12345) % (1 << 31)
            row.append(lo + (hi - lo) * (state / (1 << 31)))
        out.append(row)
    return out


def imbalanced(channels=16, width=24, out=12, spread=100.0):
    """Balanced base pair, then channel gains g_i log-spaced over
    [1/spread, spread] folded into w1 rows / inverse into w2 cols.
    The composed function is unchanged; ranges are wildly imbalanced."""
    w1 = lcg_matrix(channels, width, seed=777)
    b1 = [0.1 * ((i % 5) - 2) for i in range(channels)]
    w2 = lcg_matrix(out, channels, seed=999)
    gains = [
        spread ** (2.0 * i / (channels - 1) - 1.0) for i in range(channels)
    ]
    w1 = [[v * gains[i] for v in row] for i, row in enumerate(w1)]
    b1 = [b1[i] * gains[i] for i in range(channels)]
    w2 = [[v / gains[j] for j, v in enumerate(row)] for row in w2]
    return w1, b1, w2


class TestEqualize(unittest.TestCase):
    def test_imbalanced_pair_equalizes_and_is_exact(self):
        w1, b1, w2 = imbalanced()
        plan = equalize_pair(w1, b1, w2, activation="relu")
        self.assertGreater(plan.imbalance_before / plan.imbalance_after, 10.0)
        self.assertLess(plan.max_probe_abs_diff, 1e-9)
        self.assertEqual(plan.extra_storage_bytes_folded, 0)
        self.assertEqual(
            plan.parameter_count, 16 * 24 + 16 + 12 * 16
        )
        # per-channel ranges equal after, within 1%
        for i in range(16):
            r1 = max(plan.w1[i]) - min(plan.w1[i])
            col = [row[i] for row in plan.w2]
            r2 = max(col) - min(col)
            self.assertAlmostEqual(r1 / r2, 1.0, delta=0.01)

    def test_forward_equivalence_independent_inputs(self):
        w1, b1, w2 = imbalanced(channels=8, width=10, out=6, spread=50.0)
        plan = equalize_pair(w1, b1, w2, activation="leaky_relu", alpha=0.1)
        x = [0.3 * ((i % 7) - 3) for i in range(10)]
        y_old = forward_pair(w1, b1, w2, x, "leaky_relu", 0.1)
        y_new = forward_pair(plan.w1, plan.b1, plan.w2, x, "leaky_relu", 0.1)
        for a, b in zip(y_old, y_new):
            self.assertAlmostEqual(a, b, delta=1e-9)

    def test_identity_activation(self):
        w1, b1, w2 = imbalanced(channels=6, width=8, out=5, spread=20.0)
        plan = equalize_pair(w1, b1, w2, activation="identity")
        self.assertLess(plan.imbalance_after, plan.imbalance_before)

    def test_refuses_non_homogeneous_activations(self):
        w1, b1, w2 = imbalanced()
        for act in ("gelu", "silu", "swiglu", "sigmoid", "tanh", "softmax", ""):
            with self.assertRaises(EqualizationRefused):
                equalize_pair(w1, b1, w2, activation=act)

    def test_refuses_bad_alpha(self):
        w1, b1, w2 = imbalanced()
        for alpha in (-0.1, 1.0, 2.0, float("nan")):
            with self.assertRaises(EqualizationRefused):
                equalize_pair(w1, b1, w2, activation="leaky_relu", alpha=alpha)
        with self.assertRaises(EqualizationRefused):
            equalize_pair(w1, b1, w2, activation="relu", alpha=0.1)

    def test_refuses_already_balanced(self):
        w1 = lcg_matrix(8, 10, seed=42)
        b1 = [0.0] * 8
        w2 = lcg_matrix(6, 8, seed=43)
        with self.assertRaises(EqualizationRefused):
            equalize_pair(w1, b1, w2, activation="relu")

    def test_refuses_zero_range_channel(self):
        w1, b1, w2 = imbalanced(channels=6, width=8, out=5)
        w1[2] = [0.5] * 8  # constant row
        with self.assertRaises(EqualizationRefused):
            equalize_pair(w1, b1, w2, activation="relu")
        w1, b1, w2 = imbalanced(channels=6, width=8, out=5)
        for row in w2:
            row[3] = 0.25  # constant column
        with self.assertRaises(EqualizationRefused):
            equalize_pair(w1, b1, w2, activation="relu")

    def test_refuses_shape_and_value_problems(self):
        w1, b1, w2 = imbalanced(channels=6, width=8, out=5)
        with self.assertRaises(EqualizationRefused):
            equalize_pair(w1, b1[:-1], w2)
        with self.assertRaises(EqualizationRefused):
            equalize_pair(w1, b1, [row[:-1] for row in w2])
        with self.assertRaises(EqualizationRefused):
            equalize_pair([], [], w2)
        bad = [row[:] for row in w1]
        bad[0][0] = float("inf")
        with self.assertRaises(EqualizationRefused):
            equalize_pair(bad, b1, w2)
        bad2 = [row[:] for row in w1]
        bad2[0][0] = True
        with self.assertRaises(EqualizationRefused):
            equalize_pair(bad2, b1, w2)
        with self.assertRaises(EqualizationRefused):
            equalize_pair(w1, b1, w2, min_improvement=1.0)

    def test_refuses_extreme_scale(self):
        w1, b1, w2 = imbalanced(channels=6, width=8, out=5, spread=1e9)
        with self.assertRaises(EqualizationRefused):
            equalize_pair(w1, b1, w2, activation="relu")

    def test_scales_recover_inverse_gains_up_to_base(self):
        # With a perfectly balanced base, s_i would be 1/g_i^... here the
        # base is random, so just check scales are finite/positive and
        # monotone-ish with the injected gain ordering reversed.
        w1, b1, w2 = imbalanced()
        plan = equalize_pair(w1, b1, w2)
        self.assertTrue(all(math.isfinite(s) and s > 0 for s in plan.scales))
        # gains[0] is smallest (w1 shrunk, w2 inflated) -> s_0 smallest
        self.assertLess(plan.scales[0], plan.scales[-1])


if __name__ == "__main__":
    unittest.main()
