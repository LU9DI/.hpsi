import math
import random
import unittest

from hpsi.bitdelta import BitDelta, BitDeltaError


def oracle_delta_y(entry, x):
    """Independent dense decode of the entry, then matvec."""
    rows, cols, group = entry["rows"], entry["cols"], entry["group"]
    bits = bytes.fromhex(entry["sign_bits_hex"])
    ngroups = cols // group
    out = []
    for r in range(rows):
        total = 0.0
        for c in range(cols):
            alpha = entry["scales"][r * ngroups + c // group]
            idx = r * cols + c
            sign = 1 if (bits[idx >> 3] >> (idx & 7)) & 1 else -1
            total += (alpha * sign if alpha else 0.0) * x[c]
        out.append(total)
    return out


class TestBitDelta(unittest.TestCase):
    def setUp(self):
        rng = random.Random(77)
        self.base = [[rng.gauss(0, 0.05) for _ in range(128)]
                     for _ in range(16)]
        self.tuned = [[b + rng.gauss(0, 0.001) for b in row]
                      for row in self.base]
        self.x = [rng.gauss(0, 1) for _ in range(128)]

    def test_opt_in_strict(self):
        for bad in (False, 1, "yes", None):
            with self.assertRaises(BitDeltaError):
                BitDelta.encode(self.base, self.tuned, enabled=bad)

    def test_apply_exact_vs_oracle(self):
        for group in (16, 32, 128):
            d = BitDelta.encode(self.base, self.tuned, group=group,
                                enabled=True)
            got = d.apply_delta(self.x)
            want = oracle_delta_y(d.to_entry(), self.x)
            self.assertLessEqual(
                max(abs(a - b) for a, b in zip(got, want)), 1e-12)
            self.assertEqual(d.dense_delta_materialized, 0)

    def test_matvec_with_base(self):
        d = BitDelta.encode(self.base, self.tuned, enabled=True)
        base_y = [math.fsum(b * v for b, v in zip(row, self.x))
                  for row in self.base]
        got = d.matvec_with_base(base_y, self.x)
        want = [b + dy for b, dy in zip(base_y, d.apply_delta(self.x))]
        self.assertEqual(got, want)
        with self.assertRaises(BitDeltaError):
            d.matvec_with_base(base_y[:-1], self.x)

    def test_storage_accounting(self):
        d = BitDelta.encode(self.base, self.tuned, group=128, enabled=True)
        self.assertEqual(d.stored_bytes, 16 * 128 // 8 + 2 * 16)
        self.assertAlmostEqual(d.bits_per_weight, 1.125)

    def test_zero_delta_is_exact_and_canonical(self):
        d = BitDelta.encode(self.base, self.base, enabled=True)
        self.assertEqual(d.apply_delta(self.x), [0.0] * 16)
        self.assertTrue(all(s == 0.0 for s in d.to_entry()["scales"]))
        self.assertEqual(d.error_stats(self.base, self.base)
                         ["rel_frobenius_error"], 0.0)

    def test_roundtrip_entry(self):
        d = BitDelta.encode(self.base, self.tuned, group=32, enabled=True)
        d2 = BitDelta.from_entry(d.to_entry(), enabled=True)
        self.assertEqual(d2.apply_delta(self.x), d.apply_delta(self.x))
        self.assertEqual(d2.to_entry(), d.to_entry())

    def test_error_stats_gaussian_regime(self):
        d = BitDelta.encode(self.base, self.tuned, enabled=True)
        stats = d.error_stats(self.base, self.tuned)
        # Theory for sign+mean|.| on Gaussian delta: sqrt(1-2/pi)=0.603.
        self.assertGreater(stats["rel_frobenius_error"], 0.5)
        self.assertLess(stats["rel_frobenius_error"], 0.7)

    def test_encode_fail_closed(self):
        cases = [
            (self.base, self.tuned[:-1], {}),               # shape mismatch
            ([[1.0, float("nan")]], [[1.0, 2.0]], {"group": 2}),
            ([[True, 1.0]], [[1.0, 2.0]], {"group": 2}),    # bool
            (self.base, self.tuned, {"group": 48}),          # 128 % 48 != 0
            (self.base, self.tuned, {"group": 0}),
            (self.base, self.tuned, {"group": True}),
            ([], [], {}),
            ([[1.0], [1.0, 2.0]], [[1.0], [1.0, 2.0]], {"group": 1}),
        ]
        for base, tuned, kw in cases:
            with self.assertRaises(BitDeltaError):
                BitDelta.encode(base, tuned, enabled=True, **kw)

    def test_apply_fail_closed(self):
        d = BitDelta.encode(self.base, self.tuned, enabled=True)
        for bad_x in (self.x[:-1], [float("inf")] * 128, [True] * 128, "x"):
            with self.assertRaises(BitDeltaError):
                d.apply_delta(bad_x)

    def test_entry_fail_closed(self):
        d = BitDelta.encode(self.base, self.tuned, group=128, enabled=True)
        good = d.to_entry()

        def mutated(**kw):
            e = dict(good)
            e.update(kw)
            return e

        bad_entries = [
            mutated(rows=15),
            mutated(scales=good["scales"][:-1]),
            mutated(scales=[-1.0] + good["scales"][1:]),
            mutated(scales=[float("nan")] + good["scales"][1:]),
            mutated(scales=[0.1] + good["scales"][1:]),  # not fp16-exact
            mutated(sign_bits_hex="zz"),
            mutated(sign_bits_hex=good["sign_bits_hex"][:-2]),
            {k: v for k, v in good.items() if k != "scales"},
            dict(good, extra=1),
        ]
        for e in bad_entries:
            with self.assertRaises(BitDeltaError):
                BitDelta.from_entry(e, enabled=True)

    def test_entry_padding_and_zero_group_canonical(self):
        # 1x8, group 8: one sign byte, no padding. Use 1x4/group4 for pad.
        d = BitDelta.encode([[0.0] * 4], [[0.0] * 4], group=4, enabled=True)
        e = d.to_entry()
        e["sign_bits_hex"] = "f0"  # padding bits set
        with self.assertRaises(BitDeltaError):
            BitDelta.from_entry(e, enabled=True)
        e["sign_bits_hex"] = "01"  # sign bit in zero-scale group
        with self.assertRaises(BitDeltaError):
            BitDelta.from_entry(e, enabled=True)

    def test_deterministic(self):
        a = BitDelta.encode(self.base, self.tuned, enabled=True).to_entry()
        b = BitDelta.encode(self.base, self.tuned, enabled=True).to_entry()
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
