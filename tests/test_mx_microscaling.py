import math
import random
import unittest

from hpsi.mx_microscaling import MXEncoder, MXError, MXEntry


def enc(fmt="e2m1", block=32):
    return MXEncoder(enabled=True, fmt=fmt, block=block)


class TestMX(unittest.TestCase):
    def test_opt_in_strict(self):
        for bad in (False, 1, "yes", None):
            with self.assertRaises(MXError):
                MXEncoder(enabled=bad)
        with self.assertRaises(MXError):
            MXEncoder()  # default off

    def test_config_invalid(self):
        for kw in ({"fmt": "e3m4"}, {"fmt": 4}, {"block": 24},
                   {"block": True}, {"block": 0}):
            with self.assertRaises(MXError):
                MXEncoder(enabled=True, **kw)

    def test_e2m1_levels_exact(self):
        # values exactly representable at scale 1 (peak 6 -> exp 0)
        row = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
               -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0, 0.0] + [0.0] * 16
        e = enc()
        entry = e.encode([row])
        self.assertEqual(e.decode_row(entry, 0), row)  # lossless here

    def test_shared_exponent_power_of_two(self):
        # peak 6.1 > 6 -> scale must jump to 2 (next power of two)
        row = [6.1] + [0.5] * 31
        e = enc()
        entry = e.encode([row])
        self.assertEqual(entry.exponents[0], 127 + 1)
        dec = e.decode_row(entry, 0)
        self.assertEqual(dec[0], 6.0)          # 3.0 * 2
        self.assertEqual(dec[1], 0.0)          # 0.5/2=0.25 ties 0/0.5 -> even code 0
        # the fp16-scale int baseline keeps the small values better here
        ib = e.encode_int_group([row])
        self.assertLess(abs(ib.scales[0] * ib.codes[1] - 0.5), 0.5)

    def test_round_to_nearest_even(self):
        # 0.75 ties between 0.5 (code 1, odd) and 1.0 (code 2, even)
        row = [6.0, 0.75, 1.25] + [0.0] * 29  # 1.25 ties 1.0/1.5 -> 1.0
        e = enc()
        dec = e.decode_row(e.encode([row]), 0)
        self.assertEqual(dec[1], 1.0)
        self.assertEqual(dec[2], 1.0)

    def test_zero_block(self):
        e = enc()
        entry = e.encode([[0.0] * 64])
        self.assertEqual(e.decode_row(entry, 0), [0.0] * 64)
        self.assertEqual(e.matvec(entry, [1.0] * 64), [0.0])

    def test_matvec_matches_manual(self):
        rng = random.Random(7)
        m = [[rng.gauss(0, 0.05) for _ in range(64)] for _ in range(5)]
        x = [rng.gauss(0, 1) for _ in range(64)]
        e = enc("e3m2")
        entry = e.encode(m)
        got = e.matvec(entry, x)
        for r in range(5):
            want = sum(a * b for a, b in zip(e.decode_row(entry, r), x))
            self.assertAlmostEqual(got[r], want, places=12)
        self.assertEqual(entry.dense_materialized, 0)
        self.assertEqual(entry.downloaded_bytes, 0)

    def test_bytes_exact(self):
        e = enc("e2m1", 32)
        entry = e.encode([[0.01] * 3584])
        self.assertEqual(entry.bits_per_weight, 4.25)
        self.assertEqual(entry.stored_bytes, 3584 * 4 // 8 + 112)
        ib = e.encode_int_group([[0.01] * 3584])
        self.assertEqual(ib.bits_per_weight, 4.5)  # fp16 scale costs more
        self.assertGreater(ib.stored_bytes, entry.stored_bytes)

    def test_all_formats_roundtrip_bounded(self):
        rng = random.Random(3)
        m = [[rng.gauss(0, 0.1) for _ in range(128)] for _ in range(4)]
        for fmt in ("e2m1", "e2m3", "e3m2", "e4m3", "e5m2"):
            e = enc(fmt)
            entry = e.encode(m)
            err = max(abs(a - b) for r in range(4)
                      for a, b in zip(e.decode_row(entry, r), m[r]))
            self.assertLess(err, 0.1, fmt)  # sanity bound, not quality

    def test_e4m3_nan_code_rejected(self):
        e = enc("e4m3")
        entry = e.encode([[0.5] * 32])
        bad = MXEntry("e4m3", 32, 1, 32, entry.exponents,
                      (0x7F,) + entry.codes[1:])
        with self.assertRaises(MXError):
            e.matvec(bad, [1.0] * 32)

    def test_fail_closed_inputs(self):
        e = enc()
        for bad in ([], [[1.0] * 31], [[float("nan")] * 32],
                    [[float("inf")] * 32], [[True] * 32],
                    [[1.0] * 32, [1.0] * 64], "nope", [[1e300] * 32]):
            with self.assertRaises(MXError):
                e.encode(bad)

    def test_fail_closed_entry(self):
        e = enc()
        entry = e.encode([[0.5] * 64])
        variants = [
            MXEntry("e3m2", 32, 1, 64, entry.exponents, entry.codes),
            MXEntry("e2m1", 16, 1, 64, entry.exponents, entry.codes),
            MXEntry("e2m1", 32, 1, 64, (0xFF, 127), entry.codes),
            MXEntry("e2m1", 32, 1, 64, entry.exponents, entry.codes[:-1]),
            MXEntry("e2m1", 32, 1, 64, entry.exponents,
                    (16,) + entry.codes[1:]),
            MXEntry("e2m1", 32, 0, 64, (), ()),
        ]
        for v in variants:
            with self.assertRaises(MXError):
                e.matvec(v, [1.0] * 64)
        with self.assertRaises(MXError):
            e.matvec(entry, [1.0] * 63)
        with self.assertRaises(MXError):
            e.decode_row(entry, 1)

    def test_determinism(self):
        rng = random.Random(11)
        m = [[rng.gauss(0, 1) for _ in range(96)] for _ in range(3)]
        e = enc("e2m3")
        self.assertEqual(e.encode(m), e.encode(m))

    def test_outlier_crushes_block(self):
        # one huge weight, 31 small: MX scale follows the outlier
        row = [100.0] + [0.1] * 31
        e = enc()
        dec = e.decode_row(e.encode([row]), 0)
        self.assertTrue(all(v == 0.0 for v in dec[1:]))  # crushed to 0


if __name__ == "__main__":
    unittest.main()
