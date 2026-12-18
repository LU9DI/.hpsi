import math
import random
import unittest
from dataclasses import replace

from hpsi.activation_aware_scaling import (
    ActivationAwareScaler, ActivationScalingError)


def make(rows=32, cols=128, seed=7, salient_frac=0.05, salient_a=10.0):
    rng = random.Random(seed)
    W = [[rng.gauss(0, 0.05) for _ in range(cols)] for _ in range(rows)]
    a = [salient_a if rng.random() < salient_frac else 1.0
         for _ in range(cols)]
    return W, a, rng


def dense_matvec(W, x):
    return [sum(w * v for w, v in zip(row, x)) for row in W]


class TestActivationAwareScaling(unittest.TestCase):
    def test_opt_in_strict(self):
        for bad in (False, None, 1, "yes"):
            with self.assertRaises(ActivationScalingError):
                ActivationAwareScaler(enabled=bad)

    def test_exact_transform_before_quantization(self):
        # (W diag(s)) (x/s) == W x exactly (fp tolerance), any s > 0.
        W, a, rng = make()
        x = [rng.gauss(0, aj) for aj in a]
        s = [0.3 + (j % 7) for j in range(len(a))]
        lhs = dense_matvec([[W[i][j] * s[j] for j in range(len(a))]
                            for i in range(len(W))],
                           [x[j] / s[j] for j in range(len(a))])
        rhs = dense_matvec(W, x)
        for u, v in zip(lhs, rhs):
            self.assertAlmostEqual(u, v, places=9)

    def test_chosen_objective_never_worse_than_baseline(self):
        W, a, _ = make()
        e = ActivationAwareScaler(enabled=True).encode(W, a)
        self.assertLessEqual(e.weighted_error, e.baseline_weighted_error)
        self.assertIn(e.alpha, (0.0, 0.25, 0.5, 0.75, 1.0))
        self.assertEqual(e.dense_materialized, 0)

    def test_salient_channels_get_larger_scales(self):
        W, a, _ = make()
        e = ActivationAwareScaler(enabled=True, alpha=0.5).encode(W, a)
        sal = [e.channel_scales[j] for j in range(len(a)) if a[j] > 1]
        quiet = [e.channel_scales[j] for j in range(len(a)) if a[j] == 1]
        self.assertTrue(sal and quiet)
        self.assertGreater(min(sal), max(quiet))

    def test_uniform_activations_fall_back_to_baseline(self):
        W, _, _ = make()
        a = [2.0] * len(W[0])
        e = ActivationAwareScaler(enabled=True).encode(W, a)
        self.assertEqual(e.alpha, 0.0)  # tie -> smallest alpha
        self.assertTrue(all(s == 1.0 for s in e.channel_scales))
        self.assertAlmostEqual(e.weighted_error,
                               e.baseline_weighted_error)

    def test_held_out_error_improves_with_salient_channels(self):
        W, a, rng = make(rows=64, cols=256)
        sc = ActivationAwareScaler(enabled=True)
        e = sc.encode(W, a)
        base = ActivationAwareScaler(enabled=True, alpha=0.0).encode(W, a)
        err = err0 = 0.0
        for _ in range(60):
            x = [rng.gauss(0, aj) for aj in a]
            y = dense_matvec(W, x)
            err += sum((u - v) ** 2 for u, v in zip(y, sc.matvec(e, x)))
            err0 += sum((u - v) ** 2 for u, v in zip(y, sc.matvec(base, x)))
        self.assertLess(err, err0)

    def test_error_bound_covers_when_assumption_holds(self):
        W, a, rng = make()
        sc = ActivationAwareScaler(enabled=True)
        e = sc.encode(W, a)
        kappa = 3.0
        bounds = sc.matvec_error_bound(e, kappa)
        for _ in range(50):
            x = [max(-kappa * aj, min(kappa * aj, rng.gauss(0, aj)))
                 for aj in a]
            y, yh = dense_matvec(W, x), sc.matvec(e, x)
            for i in range(len(y)):
                self.assertLessEqual(abs(y[i] - yh[i]), bounds[i] + 1e-9)

    def test_zero_matrix_and_partial_group(self):
        sc = ActivationAwareScaler(enabled=True, group_size=64)
        W = [[0.0] * 100 for _ in range(3)]  # partial last group
        e = sc.encode(W, [1.0] * 100)
        self.assertEqual(e.weighted_error, 0.0)
        self.assertEqual(sc.matvec(e, [1.0] * 100), [0.0, 0.0, 0.0])

    def test_fail_closed_inputs(self):
        sc = ActivationAwareScaler(enabled=True)
        W, a, _ = make(rows=4, cols=16)
        bad_calls = [
            lambda: sc.encode([], a),
            lambda: sc.encode([[1.0], [1.0, 2.0]], [1.0, 1.0]),  # ragged
            lambda: sc.encode(W, a[:-1]),
            lambda: sc.encode(W, [0.0] * 16),
            lambda: sc.encode(W, [-1.0] * 16),
            lambda: sc.encode(W, [float("nan")] * 16),
            lambda: sc.encode([[True] * 16], [1.0] * 16),
            lambda: ActivationAwareScaler(enabled=True, bits=1),
            lambda: ActivationAwareScaler(enabled=True, bits=9),
            lambda: ActivationAwareScaler(enabled=True, alpha=1.5),
            lambda: ActivationAwareScaler(enabled=True, clip=0.5),
            lambda: ActivationAwareScaler(enabled=True, group_size=0),
        ]
        for call in bad_calls:
            with self.assertRaises(ActivationScalingError):
                call()

    def test_corrupted_entry_rejected(self):
        W, a, _ = make(rows=4, cols=16)
        sc = ActivationAwareScaler(enabled=True)
        e = sc.encode(W, a)
        x = [0.1] * 16
        bad_codes = [list(r) for r in e.codes]
        bad_codes[0][0] = 99
        for bad in (replace(e, codes=tuple(tuple(r) for r in bad_codes)),
                    replace(e, channel_scales=(0.0,) * 16),
                    replace(e, group_scales=((float("nan"),),) * 4),
                    replace(e, rows=99)):
            with self.assertRaises(ActivationScalingError):
                sc.matvec(bad, x)
        with self.assertRaises(ActivationScalingError):
            sc.matvec(e, x[:-1])
        with self.assertRaises(ActivationScalingError):
            sc.matvec_error_bound(e, -1.0)

    def test_byte_plan_counts_channel_scales(self):
        W, a, _ = make(rows=128, cols=512)
        e = ActivationAwareScaler(enabled=True).encode(W, a)
        plan = ActivationAwareScaler.byte_plan(e)
        self.assertEqual(plan["code_bytes"], 128 * 512 * 4 // 8)
        self.assertEqual(plan["channel_scale_bytes"], 512 * 2)
        self.assertEqual(plan["total_bytes"],
                         plan["code_bytes"] + plan["group_scale_bytes"]
                         + plan["channel_scale_bytes"] + 16)
        # channel scales are a small fraction at this shape
        self.assertLess(plan["channel_scale_bytes"] / plan["total_bytes"],
                        0.04)


if __name__ == "__main__":
    unittest.main()
