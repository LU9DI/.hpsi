import math
import random
import unittest

from hpsi.double_quant_scales import (
    DoubleQuantError,
    decode_scales,
    encode_matrix,
    encode_scales,
    scale_byte_plan,
)

ON = {"enabled": True}


def dense_matvec(m, x):
    return [sum(a * b for a, b in zip(row, x)) for row in m]


class TestScales(unittest.TestCase):
    def test_opt_in_required(self):
        with self.assertRaises(DoubleQuantError):
            encode_scales([1.0])
        with self.assertRaises(DoubleQuantError):
            encode_scales([1.0], enabled=1)  # strict bool

    def test_roundtrip_within_certified_bound(self):
        rng = random.Random(7)
        scales = [10 ** rng.uniform(-3, 1) for _ in range(1000)]
        book = encode_scales(scales, **ON)
        hat = decode_scales(book, **ON)
        bound = book.rel_error_bound()
        for s, h in zip(scales, hat):
            self.assertLessEqual(abs(h / s - 1.0), bound + 1e-12)

    def test_constant_superblock_exact(self):
        book = encode_scales([0.5] * 300, **ON)
        self.assertEqual(book.rel_error_bound(), 0.0)
        self.assertTrue(all(h == 0.5 for h in decode_scales(book, **ON)))

    def test_bad_scales_fail_closed(self):
        for bad in ([0.0], [-1.0], [float("nan")], [float("inf")],
                    [True], ["1"], []):
            with self.assertRaises(DoubleQuantError):
                encode_scales(bad, **ON)

    def test_partial_last_superblock(self):
        scales = [0.1 * (i + 1) for i in range(257)]
        book = encode_scales(scales, superblock=256, **ON)
        self.assertEqual(len(book.mins), 2)
        self.assertEqual(len(decode_scales(book, **ON)), 257)

    def test_stored_bytes_halves_fp16(self):
        book = encode_scales([0.01 * (1 + i % 7) for i in range(2560)], **ON)
        self.assertLess(book.stored_bytes(), 2 * 2560)
        self.assertEqual(book.stored_bytes(), 2560 + 8 * 10)


class TestMatrix(unittest.TestCase):
    def setUp(self):
        rng = random.Random(11)
        self.m = [[rng.gauss(0, 0.05) for _ in range(192)]
                  for _ in range(32)]
        self.x = [rng.gauss(0, 1) for _ in range(192)]

    def test_matvec_close_to_dense_and_certified(self):
        q = encode_matrix(self.m, group_size=64, bits=4, **ON)
        y, cert = q.matvec(self.x, **ON)
        ref = dense_matvec(self.m, self.x)
        # total error = base int4 quant + DQ-scale extra (<= cert)
        rms_err = (sum((a - b) ** 2 for a, b in zip(y, ref)) / len(y)) ** 0.5
        rms_ref = (sum(b * b for b in ref) / len(ref)) ** 0.5
        self.assertLess(rms_err, 0.25 * rms_ref)  # base int4 error scale
        self.assertGreaterEqual(cert, 0.0)
        self.assertEqual(q.dense_materialized, 0)

    def test_cert_bounds_dq_extra_error(self):
        # Compare DQ matvec vs same codes with exact fp scales.
        q = encode_matrix(self.m, group_size=64, bits=4, **ON)
        y, cert = q.matvec(self.x, **ON)
        # rebuild exact scales the same way encode_matrix did
        qmax = 7
        exact = []
        for r in self.m:
            for g in range(3):
                peak = max(abs(v) for v in r[g * 64:(g + 1) * 64])
                exact.append(peak / qmax if peak > 0 else 1.0)
        y_fp = []
        for i in range(32):
            acc = 0.0
            for g in range(3):
                dot = sum(q.codes[i][j] * self.x[j]
                          for j in range(g * 64, (g + 1) * 64))
                acc += exact[i * 3 + g] * dot
            y_fp.append(acc)
        worst = max(abs(a - b) for a, b in zip(y, y_fp))
        self.assertLessEqual(worst, cert + 1e-12)

    def test_zero_matrix(self):
        q = encode_matrix([[0.0] * 64], **ON)
        y, cert = q.matvec([1.0] * 64, **ON)
        self.assertEqual(y, [0.0])
        self.assertEqual(cert, 0.0)

    def test_ragged_and_bad_inputs(self):
        with self.assertRaises(DoubleQuantError):
            encode_matrix([[1.0], [1.0, 2.0]], **ON)
        with self.assertRaises(DoubleQuantError):
            encode_matrix([[float("nan")]], **ON)
        q = encode_matrix(self.m, **ON)
        with self.assertRaises(DoubleQuantError):
            q.matvec([0.0] * 10, **ON)
        with self.assertRaises(DoubleQuantError):
            q.matvec(self.x)  # no opt-in

    def test_partial_last_group(self):
        m = [[0.01 * (i + j) for j in range(100)] for i in range(4)]
        q = encode_matrix(m, group_size=64, bits=4, **ON)
        self.assertEqual(q.groups_per_row, 2)
        y, _ = q.matvec([1.0] * 100, **ON)
        self.assertEqual(len(y), 4)


class TestBytePlan(unittest.TestCase):
    def test_plan_math(self):
        p = scale_byte_plan(7_000_000_000, group_size=64, bits=4, **ON)
        self.assertEqual(p["weight_bytes"], 3_500_000_000)
        self.assertGreater(p["saved_bytes"], 0)
        self.assertLess(p["total_dq_scales"], p["total_fp16_scales"])
        self.assertEqual(p["dense_materialized"], 0)

    def test_int2_scale_overhead_share_bigger(self):
        p4 = scale_byte_plan(10**9, group_size=64, bits=4, **ON)
        p2 = scale_byte_plan(10**9, group_size=64, bits=2, **ON)
        self.assertGreater(p2["saved_frac_of_total"],
                           p4["saved_frac_of_total"])

    def test_plan_fail_closed(self):
        with self.assertRaises(DoubleQuantError):
            scale_byte_plan(0, **ON)
        with self.assertRaises(DoubleQuantError):
            scale_byte_plan(100, bits=3.5, **ON)


if __name__ == "__main__":
    unittest.main()
