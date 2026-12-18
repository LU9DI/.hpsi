import math
import random
import unittest

from hpsi.ternary_weights import (TernaryError, TernaryWeights,
                                  pack_trits, unpack_trits)


def mat(rows=8, cols=128, seed=7, scale=0.05):
    rng = random.Random(seed)
    return [[rng.gauss(0, scale) for _ in range(cols)] for _ in range(rows)]


class TestTernary(unittest.TestCase):
    def test_opt_in_strict(self):
        for bad in (False, 1, "yes", None):
            with self.assertRaises(TernaryError):
                TernaryWeights.encode(mat(), group=64, enabled=bad)

    def test_pack_roundtrip_all_patterns(self):
        rng = random.Random(1)
        for n in (0, 1, 4, 5, 6, 127, 1000):
            codes = [rng.choice((-1, 0, 1)) for _ in range(n)]
            packed = pack_trits(codes)
            self.assertEqual(len(packed), (n + 4) // 5)
            self.assertEqual(unpack_trits(packed, n), codes)

    def test_pack_rejects(self):
        for bad in ([2], [True], [0.5]):
            with self.assertRaises(TernaryError):
                pack_trits(bad)
        with self.assertRaises(TernaryError):
            unpack_trits(bytes([243]), 5)
        with self.assertRaises(TernaryError):
            unpack_trits(bytes([0, 0]), 5)

    def test_exact_bytes_and_bpw(self):
        w = TernaryWeights.encode(mat(8, 128), group=64, enabled=True)
        # codes 1024 trits -> ceil(1024/5)=205 B; scales 8*2 groups*2B=32
        self.assertEqual(w.stored_bytes(), 205 + 32)
        self.assertAlmostEqual(w.bits_per_weight(), 8 * 237 / 1024)

    def test_zero_matrix_exact(self):
        w = TernaryWeights.encode([[0.0] * 64], group=64, enabled=True)
        self.assertEqual(w.decode_row(0), [0.0] * 64)
        self.assertEqual(w.sparsity(), 1.0)
        self.assertEqual(w.matvec([1.0] * 64), [0.0])

    def test_constant_group(self):
        w = TernaryWeights.encode([[0.25] * 64], group=64, enabled=True)
        self.assertTrue(all(abs(v - 0.25) < 1e-3 for v in w.decode_row(0)))

    def test_error_bound_absmean(self):
        m = mat(16, 256)
        w = TernaryWeights.encode(m, group=128, enabled=True)
        clipped = 0
        for r in range(16):
            dec = w.decode_row(r)
            for j, (orig, got) in enumerate(zip(m[r], dec)):
                scale = w.scales[r * 2 + j // 128]
                if abs(orig) <= 1.5 * scale:
                    # unclipped: rounding err <= scale/2
                    self.assertLessEqual(abs(orig - got), scale / 2 + 1e-9)
                else:
                    clipped += 1  # outlier err unbounded (honest negative)
        self.assertGreater(clipped, 0)

    def test_mse_mode_not_worse_than_absmean(self):
        m = mat(16, 256, seed=3)
        for mode in ("absmean", "mse"):
            w = TernaryWeights.encode(m, group=128, mode=mode, enabled=True)
            err = sum((m[r][j] - w.decode_row(r)[j]) ** 2
                      for r in range(16) for j in range(256))
            if mode == "absmean":
                base = err
            else:
                self.assertLessEqual(err, base + 1e-12)

    def test_matvec_matches_decoded(self):
        m = mat(8, 128)
        w = TernaryWeights.encode(m, group=64, mode="mse", enabled=True)
        rng = random.Random(9)
        x = [rng.gauss(0, 1) for _ in range(128)]
        got = w.matvec(x)
        for r in range(8):
            exp = sum(a * b for a, b in zip(w.decode_row(r), x))
            self.assertAlmostEqual(got[r], exp, places=9)

    def test_fail_closed_inputs(self):
        for bad_m, kw in [
                ([[float("nan")] * 64], {}), ([[float("inf")] * 64], {}),
                ([[True] * 64], {}), ([[0.1] * 64, [0.1] * 32], {}),
                ([], {}), ([[]], {}), (mat(2, 96), {"group": 64}),
                (mat(), {"group": -5}), (mat(), {"group": 0}),
                (mat(), {"mode": "nf4"})]:
            with self.assertRaises(TernaryError):
                TernaryWeights.encode(bad_m, enabled=True,
                                      **{"group": 64, **kw})

    def test_entry_roundtrip_and_corruption(self):
        w = TernaryWeights.encode(mat(4, 130 - 2), group=64, enabled=True)
        w2 = TernaryWeights.from_entry(w.to_entry(), enabled=True)
        self.assertEqual(w2.matvec([0.01] * 128), w.matvec([0.01] * 128))
        e = w.to_entry()
        for mut in ({"packed": bytes([255]) + e["packed"][1:]},
                    {"scales": [-1.0] + e["scales"][1:]},
                    {"scales": e["scales"][:-1]},
                    {"rows": 5}, {"mode": "x"}, {"group": 32}):
            bad = {**e, **mut}
            with self.assertRaises(TernaryError):
                TernaryWeights.from_entry(bad, enabled=True)
        with self.assertRaises(TernaryError):
            TernaryWeights.from_entry(e, enabled=1)

    def test_padding_trits_enforced(self):
        # 1 row x 65 cols needs group dividing 65: use group=65
        w = TernaryWeights.encode(mat(1, 65), group=65, enabled=True)
        e = w.to_entry()  # 65 trits = 13 bytes exact, no padding
        self.assertEqual(len(e["packed"]), 13)
        # craft entry with padding: rows*cols=64 -> 13 bytes, 1 pad trit
        w = TernaryWeights.encode(mat(1, 64), group=64, enabled=True)
        e = w.to_entry()
        last = bytearray(e["packed"])
        # corrupt pad digit (most significant) to 2 instead of 1
        last[-1] += 3 ** 4
        if last[-1] <= 242:
            with self.assertRaises(TernaryError):
                TernaryWeights.from_entry({**e, "packed": bytes(last)},
                                          enabled=True)

    def test_matvec_fail_closed(self):
        w = TernaryWeights.encode(mat(2, 64), group=64, enabled=True)
        for bad in ([1.0] * 63, [float("nan")] * 64, [True] * 64, "x"):
            with self.assertRaises(TernaryError):
                w.matvec(bad)
        with self.assertRaises(TernaryError):
            w.decode_row(2)

    def test_determinism(self):
        m = mat()
        a = TernaryWeights.encode(m, group=64, mode="mse", enabled=True)
        b = TernaryWeights.encode(m, group=64, mode="mse", enabled=True)
        self.assertEqual(a.packed, b.packed)
        self.assertEqual(a.scales, b.scales)


if __name__ == "__main__":
    unittest.main()
