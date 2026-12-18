import math
import random
import unittest

from hpsi.sigma_delta_quant import (
    SigmaDeltaError, dequantize_row, quantize_matrix, quantize_row,
    select_alpha,
)


def rows(seed=1, n=16, width=256):
    rng = random.Random(seed)
    return [[rng.gauss(0, 1) for _ in range(width)] for _ in range(n)]


def acts(kind, seed, n=16, width=256):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        if kind == "dc":
            v = [1.0] * width
        elif kind == "smooth":
            ph = rng.uniform(0, 6.28)
            v = [math.sin(2 * math.pi * i / 64 + ph) for i in range(width)]
        elif kind == "alt":
            v = [1.0 if i % 2 == 0 else -1.0 for i in range(width)]
        else:
            v = [rng.gauss(0, 1) for _ in range(width)]
        rms = math.sqrt(sum(x * x for x in v) / width)
        out.append([x / rms for x in v])
    return out


class TestSigmaDelta(unittest.TestCase):
    def test_opt_in_strict(self):
        for bad in (False, 1, "yes", None):
            with self.assertRaises(SigmaDeltaError):
                quantize_row([0.1, -0.2], enabled=bad)
            with self.assertRaises(SigmaDeltaError):
                select_alpha(rows(), acts("dc", 2), enabled=bad)

    def test_invalid_inputs_fail_closed(self):
        for kw in (dict(bits=5), dict(bits=True), dict(alpha=-0.1),
                   dict(alpha=1.1), dict(alpha=float("nan"))):
            with self.assertRaises(SigmaDeltaError):
                quantize_row([0.1, 0.2], enabled=True, **kw)
        for bad in ([], [True, 0.1], [float("inf")], [float("nan")],
                    "abc", None):
            with self.assertRaises(SigmaDeltaError):
                quantize_row(bad, enabled=True)

    def test_alpha0_is_plain_rtn(self):
        q = quantize_row([0.0, 0.4, -0.4, 0.9, -0.9], bits=4, alpha=0.0,
                         enabled=True)
        self.assertAlmostEqual(q.scale, 0.9 / 7)
        self.assertEqual(q.codes, (0, 3, -3, 7, -7))
        self.assertFalse(q.certificate_valid)

    def test_certificate_prefix_bound_alpha1(self):
        for bits in (2, 3, 4, 8):
            for row in rows(seed=bits, n=8, width=512):
                q = quantize_row(row, bits=bits, alpha=1.0, enabled=True)
                self.assertTrue(q.certificate_valid)
                self.assertEqual(q.saturated, 0)
                self.assertLessEqual(q.max_prefix_error_lsb, 0.5 + 1e-9)
                # telescoping identity: total error == -final carry
                total = sum(c - x / q.scale
                            for c, x in zip(q.codes, row))
                self.assertAlmostEqual(total, -q.final_carry_lsb, places=6)

    def test_no_saturation_at_peak(self):
        row = [1.0, -1.0, 1.0, -1.0] * 64
        for bits in (2, 4, 8):
            q = quantize_row(row, bits=bits, alpha=1.0, enabled=True)
            self.assertEqual(q.saturated, 0)
            qmax = (1 << (bits - 1)) - 1
            self.assertTrue(all(-qmax - 1 <= c <= qmax for c in q.codes))

    def test_zero_row(self):
        q = quantize_row([0.0] * 10, bits=4, alpha=1.0, enabled=True)
        self.assertEqual(q.codes, (0,) * 10)
        self.assertEqual(q.weight_mse, 0.0)

    def test_dc_output_error_collapses(self):
        w = rows(seed=3, n=32, width=1024)
        x = [1.0] * 1024
        def out_mse(alpha):
            tot = 0.0
            for row in w:
                q = quantize_row(row, bits=4, alpha=alpha, enabled=True)
                err = sum(c * q.scale - wi
                          for c, wi in zip(q.codes, row))
                tot += err * err
            return tot / len(w)
        self.assertLess(out_mse(1.0), out_mse(0.0) / 50)

    def test_pointwise_mse_grows_negative(self):
        w = rows(seed=4, n=16, width=512)
        mse = lambda a: sum(
            quantize_row(r, bits=4, alpha=a, enabled=True).weight_mse
            for r in w) / len(w)
        self.assertGreater(mse(1.0), mse(0.0))

    def test_dequantize_validation(self):
        self.assertEqual(
            dequantize_row([1, -2], 0.5, bits=4, enabled=True), [0.5, -1.0])
        for codes, scale in (([8], 0.5), ([True], 0.5), ([1], 0.0),
                             ([1], float("inf")), ([], 0.5)):
            with self.assertRaises(SigmaDeltaError):
                dequantize_row(codes, scale, bits=4, enabled=True)

    def test_matrix_ragged_rejected(self):
        with self.assertRaises(SigmaDeltaError):
            quantize_matrix([[0.1, 0.2], [0.1]], enabled=True)
        qs = quantize_matrix(rows(n=3, width=32), enabled=True)
        self.assertEqual(len(qs), 3)

    def test_selector_smooth_picks_high_alpha(self):
        sel = select_alpha(rows(seed=5), acts("smooth", 6), bits=4,
                           enabled=True)
        self.assertGreaterEqual(sel.alpha, 0.75)
        self.assertFalse(sel.fell_back_to_rtn)
        self.assertGreater(sel.improvement_ratio, 5)

    def test_selector_iid_and_alt_fall_back_to_rtn(self):
        for kind in ("iid", "alt"):
            sel = select_alpha(rows(seed=7), acts(kind, 8), bits=4,
                               enabled=True)
            self.assertEqual(sel.alpha, 0.0, kind)
            self.assertTrue(sel.fell_back_to_rtn, kind)

    def test_selector_min_improvement_forces_rtn(self):
        sel = select_alpha(rows(seed=5), acts("smooth", 6), bits=4,
                           min_improvement=1e9, enabled=True)
        self.assertEqual(sel.alpha, 0.0)
        self.assertTrue(sel.fell_back_to_rtn)

    def test_selector_insufficient_calibration_raises(self):
        with self.assertRaises(SigmaDeltaError):
            select_alpha(rows(), acts("dc", 2, n=4), enabled=True)
        with self.assertRaises(SigmaDeltaError):
            select_alpha(rows(width=128), acts("dc", 2, width=256),
                         enabled=True)
        with self.assertRaises(SigmaDeltaError):
            select_alpha(rows(), acts("dc", 2), min_improvement=0.5,
                         enabled=True)

    def test_deterministic(self):
        r = rows(seed=9, n=1, width=128)[0]
        a = quantize_row(r, bits=4, alpha=0.75, enabled=True)
        b = quantize_row(r, bits=4, alpha=0.75, enabled=True)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
