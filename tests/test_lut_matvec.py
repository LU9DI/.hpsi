import math
import random
import unittest

from hpsi.lut_matvec import EncodedLutWeights, LutMatvec, LutMatvecError


def dequant_oracle(enc, x):
    """Independent reference: rebuild dequantized weights, multiply."""
    g, offset = enc.group_size, ((1 << enc.bits) - 1) / 2.0
    out = []
    for r in range(enc.rows):
        total = 0.0
        for c in range(enc.cols):
            gi, p = c // g, c % g
            code = sum(((enc.masks[r][gi][k] >> p) & 1) << k
                       for k in range(enc.bits))
            total += enc.scales[r][c // enc.scale_group] * (code - offset) * x[c]
        out.append(total)
    return out


class LutMatvecTests(unittest.TestCase):
    def test_opt_in_strict(self):
        for bad in (False, 1, "yes", None):
            with self.assertRaises(LutMatvecError):
                LutMatvec(enabled=bad)
        LutMatvec(enabled=True)

    def test_invalid_config(self):
        for kw in ({"bits": 0}, {"bits": 9}, {"bits": True},
                   {"group_size": 1}, {"group_size": 17},
                   {"group_size": 8.0}, {"scale_group": 12},
                   {"scale_group": 4}):
            with self.assertRaises(LutMatvecError):
                LutMatvec(enabled=True, **kw)

    def test_exact_vs_dequant_oracle_random(self):
        rng = random.Random(42)
        for bits, g, rows, cols in ((4, 8, 16, 64), (2, 8, 8, 32),
                                    (3, 4, 12, 40), (4, 8, 5, 30),
                                    (1, 16, 4, 48), (8, 8, 4, 24)):
            m = [[rng.gauss(0, 0.05) for _ in range(cols)]
                 for _ in range(rows)]
            x = [rng.gauss(0, 1) for _ in range(cols)]
            lut = LutMatvec(enabled=True, bits=bits, group_size=g)
            enc = lut.encode(m)
            got, want = lut.matvec(enc, x), dequant_oracle(enc, x)
            for a, b in zip(got, want):
                self.assertAlmostEqual(a, b, places=9)

    def test_zero_matrix_and_zero_activation(self):
        lut = LutMatvec(enabled=True, bits=4, group_size=8)
        enc = lut.encode([[0.0] * 16, [0.0] * 16])
        self.assertEqual(lut.matvec(enc, [1.0] * 16),
                         dequant_oracle(enc, [1.0] * 16))
        enc2 = lut.encode([[0.1, -0.2] * 8])
        self.assertEqual(lut.matvec(enc2, [0.0] * 16), [0.0])

    def test_partial_last_group(self):
        rng = random.Random(7)
        m = [[rng.gauss(0, 1) for _ in range(30)] for _ in range(3)]
        x = [rng.gauss(0, 1) for _ in range(30)]  # 30 = 3*8 + 6
        lut = LutMatvec(enabled=True, bits=4, group_size=8)
        enc = lut.encode(m)
        for a, b in zip(lut.matvec(enc, x), dequant_oracle(enc, x)):
            self.assertAlmostEqual(a, b, places=9)

    def test_quantization_error_bounded_by_half_step(self):
        # |w - dequant| <= scale/2 per weight => output error bound.
        rng = random.Random(3)
        m = [[rng.gauss(0, 0.1) for _ in range(64)] for _ in range(8)]
        x = [rng.gauss(0, 1) for _ in range(64)]
        lut = LutMatvec(enabled=True, bits=4, group_size=8)
        enc = lut.encode(m)
        got = lut.matvec(enc, x)
        for r in range(8):
            exact = sum(m[r][c] * x[c] for c in range(64))
            bound = sum(enc.scales[r][c // enc.scale_group] / 2 * abs(x[c])
                        for c in range(64))
            self.assertLessEqual(abs(got[r] - exact), bound + 1e-12)

    def test_ops_plan_win_and_negative(self):
        lut = LutMatvec(enabled=True, bits=4, group_size=8)
        big = lut.ops_plan(3584, 3584)
        self.assertLess(big["ops_ratio_vs_direct"], 0.51)
        self.assertEqual(big["weight_multiplies_in_lut_path"], 0)
        # Negative: tiny matrix, table build dominates.
        small = lut.ops_plan(4, 64)
        self.assertGreater(small["ops_ratio_vs_direct"], 1.0)
        # Negative: bits == group_size => no lookup saving at all.
        wide = LutMatvec(enabled=True, bits=8, group_size=8)
        self.assertGreaterEqual(wide.ops_plan(1024, 1024)
                                ["ops_ratio_vs_direct"], 1.0)

    def test_byte_plan(self):
        lut = LutMatvec(enabled=True, bits=4, group_size=8)
        plan = lut.byte_plan(3584, 3584)
        self.assertEqual(plan["mask_bytes"], 3584 * 3584 // 2)
        self.assertEqual(plan["downloaded_bytes"], 0)
        self.assertGreater(plan["bits_per_weight"], 4.0)
        self.assertLess(plan["bits_per_weight"], 4.3)

    def test_encode_fail_closed(self):
        lut = LutMatvec(enabled=True)
        for bad in ([], [[1.0], [1.0, 2.0]], [[float("nan")]],
                    [[float("inf")]], [[True]], "nope", [[]]):
            with self.assertRaises(LutMatvecError):
                lut.encode(bad)

    def test_matvec_fail_closed_and_corrupted(self):
        lut = LutMatvec(enabled=True, bits=4, group_size=8)
        enc = lut.encode([[0.1] * 16])
        for bad_x in ([1.0] * 15, [float("nan")] * 16, [True] * 16):
            with self.assertRaises(LutMatvecError):
                lut.matvec(enc, bad_x)
        corrupt = EncodedLutWeights(
            rows=1, cols=16, bits=4, group_size=8,
            scales=((1.0,),), masks=(((999, 0, 0, 0), (0, 0, 0, 0)),))
        with self.assertRaises(LutMatvecError):
            lut.matvec(corrupt, [1.0] * 16)
        bad_scale = EncodedLutWeights(
            rows=1, cols=16, bits=4, group_size=8,
            scales=((0.0,),), masks=(((0, 0, 0, 0), (0, 0, 0, 0)),))
        with self.assertRaises(LutMatvecError):
            lut.matvec(bad_scale, [1.0] * 16)
        with self.assertRaises(LutMatvecError):
            lut.matvec("nope", [1.0] * 16)

    def test_determinism_and_no_dense(self):
        rng = random.Random(11)
        m = [[rng.gauss(0, 1) for _ in range(32)] for _ in range(4)]
        lut = LutMatvec(enabled=True, bits=2, group_size=8)
        a, b = lut.encode(m), lut.encode(m)
        self.assertEqual(a, b)
        self.assertEqual(a.dense_materialized, 0)
        x = [rng.gauss(0, 1) for _ in range(32)]
        self.assertEqual(lut.matvec(a, x), lut.matvec(b, x))
        self.assertTrue(all(math.isfinite(v) for v in lut.matvec(a, x)))


if __name__ == "__main__":
    unittest.main()
