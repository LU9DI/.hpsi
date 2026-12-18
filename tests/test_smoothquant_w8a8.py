import dataclasses
import math
import random
import unittest

from hpsi.smoothquant_w8a8 import (
    SmoothQuantError, SmoothQuantW8A8, smooth_activation, smooth_weights)


def make(rng, rows=32, cols=64, outliers=(0, 1), scale=30.0):
    w = [[rng.gauss(0, 0.05) for _ in range(cols)] for _ in range(rows)]
    def acts(n, outs):
        return [[rng.gauss(0, 1) * (scale if j in outs else 1)
                 for j in range(cols)] for _ in range(n)]
    return w, acts


def relerr(enc, entry, w, xs):
    num = den = 0.0
    for x in xs:
        ref = [sum(w[i][j] * x[j] for j in range(len(x)))
               for i in range(len(w))]
        got = enc.matvec(entry, x)
        num += sum((a - b) ** 2 for a, b in zip(ref, got))
        den += sum(a * a for a in ref)
    return num / den


class SmoothQuantTest(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(44)
        self.w, self.acts = make(self.rng)
        self.cal = self.acts(128, (0, 1))
        self.held = self.acts(128, (0, 1))
        self.enc = SmoothQuantW8A8(enabled=True)

    def test_opt_in_strict(self):
        for bad in (False, 1, "yes", None):
            with self.assertRaises(SmoothQuantError):
                SmoothQuantW8A8(enabled=bad)

    def test_invalid_config(self):
        for kw in ({"alpha": -0.1}, {"alpha": 1.1}, {"alpha": True},
                   {"weight_bits": 9}, {"act_bits": 1},
                   {"weight_bits": 8.0}, {"max_smoothing_ratio": 0.5}):
            with self.assertRaises(SmoothQuantError):
                SmoothQuantW8A8(enabled=True, **kw)

    def test_unquantized_smoothing_is_exact(self):
        entry = self.enc.encode(self.w, calibration_activations=self.cal)
        w2 = smooth_weights(self.w, entry.smoothing)
        for x in self.held[:8]:
            x2 = smooth_activation(x, entry.smoothing)
            ref = [sum(self.w[i][j] * x[j] for j in range(len(x)))
                   for i in range(len(self.w))]
            got = [sum(w2[i][j] * x2[j] for j in range(len(x)))
                   for i in range(len(self.w))]
            for a, b in zip(ref, got):
                self.assertAlmostEqual(a, b, places=9)

    def test_smoothed_beats_plain_with_outliers(self):
        smooth = relerr(self.enc, self.enc.encode(
            self.w, calibration_activations=self.cal), self.w, self.held)
        plain = relerr(self.enc, self.enc.encode_plain(self.w),
                       self.w, self.held)
        self.assertLess(smooth, 0.35 * plain)

    def test_alpha_interior_optimum(self):
        errs = {}
        for alpha in (0.0, 0.5, 1.0):
            enc = SmoothQuantW8A8(enabled=True, alpha=alpha)
            errs[alpha] = relerr(enc, enc.encode(
                self.w, calibration_activations=self.cal),
                self.w, self.held)
        self.assertLess(errs[0.5], errs[0.0])
        self.assertLess(errs[0.5], errs[1.0])

    def test_shifted_outliers_hurt(self):
        shifted = self.acts(128, (10, 11))
        smooth = relerr(self.enc, self.enc.encode(
            self.w, calibration_activations=self.cal), self.w, shifted)
        plain = relerr(self.enc, self.enc.encode_plain(self.w),
                       self.w, shifted)
        self.assertGreater(smooth, 1.5 * plain)  # honest negative

    def test_zero_activation_and_dead_channel(self):
        entry = self.enc.encode(self.w, act_absmax=[0.0] * 64)
        self.assertEqual(entry.dead_channels, 64)
        self.assertTrue(all(s == 1.0 for s in entry.smoothing))
        self.assertEqual(self.enc.matvec(entry, [0.0] * 64), [0.0] * 32)

    def test_exactly_one_calibration_source(self):
        with self.assertRaises(SmoothQuantError):
            self.enc.encode(self.w)
        with self.assertRaises(SmoothQuantError):
            self.enc.encode(self.w, calibration_activations=self.cal,
                            act_absmax=[1.0] * 64)

    def test_fail_closed_inputs(self):
        for bad in ([[1.0], [1.0, 2.0]], [[float("nan")]], [[True]],
                    [], [[float("inf")]]):
            with self.assertRaises(SmoothQuantError):
                self.enc.encode_plain(bad)
        with self.assertRaises(SmoothQuantError):
            self.enc.encode(self.w, act_absmax=[1.0] * 63)
        with self.assertRaises(SmoothQuantError):
            self.enc.encode(self.w, act_absmax=[-1.0] * 64)
        entry = self.enc.encode_plain(self.w)
        with self.assertRaises(SmoothQuantError):
            self.enc.matvec(entry, [0.0] * 63)
        with self.assertRaises(SmoothQuantError):
            self.enc.matvec(entry, [float("nan")] * 64)

    def test_corrupted_entry_fail_closed(self):
        entry = self.enc.encode(self.w, calibration_activations=self.cal)
        bad_codes = dataclasses.replace(
            entry, codes=((999,) + entry.codes[0][1:],) + entry.codes[1:])
        bad_scale = dataclasses.replace(
            entry, row_scales=(0.0,) + entry.row_scales[1:])
        bad_smooth = dataclasses.replace(
            entry, smoothing=(-1.0,) + entry.smoothing[1:])
        for bad in (bad_codes, bad_scale, bad_smooth, "nope"):
            with self.assertRaises(SmoothQuantError):
                self.enc.matvec(bad, [0.1] * 64)

    def test_bytes_overhead_and_dense_zero(self):
        smooth = self.enc.encode(self.w, calibration_activations=self.cal)
        plain = self.enc.encode_plain(self.w)
        self.assertEqual(smooth.stored_bytes - plain.stored_bytes, 64 * 4)
        self.assertEqual(smooth.dense_materialized, 0)
        self.assertLess(smooth.stored_bytes, 32 * 64 * 2)  # vs fp16

    def test_determinism_and_clamp_counted(self):
        a = self.enc.encode(self.w, calibration_activations=self.cal)
        b = self.enc.encode(self.w, calibration_activations=self.cal)
        self.assertEqual(a, b)
        tight = SmoothQuantW8A8(enabled=True, max_smoothing_ratio=1.5)
        entry = tight.encode(self.w, calibration_activations=self.cal)
        self.assertGreater(entry.clamped_channels, 0)
        self.assertTrue(all(1 / 1.5 <= s <= 1.5
                            for s in entry.smoothing))


if __name__ == "__main__":
    unittest.main()
