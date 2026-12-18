import math
import random
import unittest

from hpsi.sparse_outlier import (Entry, SparseOutlierCodec,
                                 SparseOutlierError)


def codec(**kw):
    kw.setdefault("enabled", True)
    kw.setdefault("max_weighted_error", 0.01)
    return SparseOutlierCodec(**kw)


class TestSparseOutlier(unittest.TestCase):
    def test_opt_in_required(self):
        for bad in ({}, {"enabled": False}, {"enabled": 1}):
            with self.assertRaises(SparseOutlierError):
                SparseOutlierCodec(max_weighted_error=0.01, **bad)

    def test_certificate_is_exact(self):
        rng = random.Random(7)
        w = [rng.gauss(0, 1) for _ in range(512)]
        s = [rng.random() * 2 for _ in range(512)]
        e = codec(max_weighted_error=0.3, max_outlier_fraction=0.25).encode(w, s)
        dec = SparseOutlierCodec.decode(e)
        resid = math.sqrt(sum((a - b) ** 2 for a, b in zip(w, dec)))
        self.assertAlmostEqual(e.residual_l2, resid, places=12)
        self.assertAlmostEqual(
            e.max_weighted_error,
            max(s[i] * abs(w[i] - dec[i]) for i in range(512)), places=12)
        self.assertLessEqual(e.max_weighted_error, 0.3 + 1e-12)

    def test_outliers_stored_exact(self):
        w = [0.01] * 63 + [10.0]  # one huge weight inflates group scale
        s = [1.0] * 64
        e = codec(max_weighted_error=0.3, max_outlier_fraction=0.25).encode(w, s)
        dec = SparseOutlierCodec.decode(e)
        self.assertIn(63, [i for i, _ in e.outliers])
        self.assertEqual(dec[63], 10.0)

    def test_budget_exceeded_fails_closed(self):
        rng = random.Random(1)
        w = [rng.gauss(0, 1) for _ in range(256)]
        with self.assertRaises(SparseOutlierError):
            codec(max_weighted_error=1e-9,
                  max_outlier_fraction=0.0).encode(w, [1.0] * 256)

    def test_exact_fallback_flagged(self):
        rng = random.Random(1)
        w = [rng.gauss(0, 1) for _ in range(256)]
        e = codec(max_weighted_error=1e-9, max_outlier_fraction=0.0,
                  allow_exact_fallback=True).encode(w, [1.0] * 256)
        self.assertEqual(e.mode, "exact_fallback")
        self.assertEqual(SparseOutlierCodec.decode(e), w)
        self.assertEqual(e.residual_l2, 0.0)
        self.assertGreater(e.modelled_bytes(), 2 * 256)  # header overhead

    def test_zero_weights(self):
        e = codec().encode([0.0] * 128, [1.0] * 128)
        self.assertEqual(e.outlier_count, 0)
        self.assertEqual(e.residual_l2, 0.0)
        self.assertEqual(SparseOutlierCodec.decode(e), [0.0] * 128)

    def test_zero_sensitivity_never_extracts(self):
        rng = random.Random(3)
        w = [rng.gauss(0, 5) for _ in range(128)]
        e = codec(max_weighted_error=1e-9,
                  max_outlier_fraction=0.0).encode(w, [0.0] * 128)
        self.assertEqual(e.outlier_count, 0)
        self.assertGreater(e.residual_l2, 0)  # unweighted error remains

    def test_matvec_bound_covers_real_error(self):
        rng = random.Random(11)
        for _ in range(50):
            w = [rng.gauss(0, 1) for _ in range(128)]
            x = [rng.gauss(0, 1) for _ in range(128)]
            e = codec(max_weighted_error=0.3, max_outlier_fraction=0.25).encode(w, [1.0] * 128)
            dec = SparseOutlierCodec.decode(e)
            real = abs(sum((w[i] - dec[i]) * x[i] for i in range(128)))
            bound = SparseOutlierCodec.matvec_error_bound(
                e, math.sqrt(sum(v * v for v in x)))
            self.assertLessEqual(real, bound + 1e-9)

    def test_bytes_model(self):
        e = codec().encode([0.0] * 4096, [1.0] * 4096)
        # 16 header + 2048 codes + 64 groups*2 scales, no outliers
        self.assertEqual(e.modelled_bytes(), 16 + 2048 + 128)
        self.assertLess(e.modelled_bytes(), 2 * 4096)

    def test_fail_closed_inputs(self):
        c = codec()
        bad_calls = [
            ([], []), ([1.0], [1.0, 2.0]), ([float("nan")], [1.0]),
            ([float("inf")], [1.0]), ([True], [1.0]), (["1"], [1.0]),
            ([1.0], [-1.0]), ([1.0], [float("nan")]), ("x", [1.0]),
        ]
        for w, s in bad_calls:
            with self.assertRaises(SparseOutlierError):
                c.encode(w, s)
        for kw in ({"max_weighted_error": 0}, {"max_weighted_error": -1},
                   {"max_weighted_error": None},
                   {"max_outlier_fraction": 0.5},
                   {"max_outlier_fraction": -0.1}, {"group_size": 0},
                   {"group_size": True}, {"outlier_ratio": 1.0}):
            with self.assertRaises(SparseOutlierError):
                codec(**kw)
        with self.assertRaises(SparseOutlierError):
            SparseOutlierCodec.decode("nope")
        corrupt = Entry("sparse_outlier", 4, 2, (0, 0, 0, 0), (1.0, 1.0),
                        ((99, 1.0),), (), 0.0, 0.0, 0.0)
        with self.assertRaises(SparseOutlierError):
            SparseOutlierCodec.decode(corrupt)


if __name__ == "__main__":
    unittest.main()
