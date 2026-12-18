import copy
import math
import random
import unittest

from hpsi.dct_block_weights import DctBlockError, DctBlockWeights, dct_matrix


def smooth(rows=8, cols=64, seed=7):
    rng = random.Random(seed)
    out = []
    for _ in range(rows):
        v, row = 0.0, []
        for _ in range(cols):
            v = 0.95 * v + rng.gauss(0, 0.3)
            row.append(v)
        out.append(row)
    return out


class TestDctBlock(unittest.TestCase):
    def test_opt_in_strict(self):
        for bad in (False, 1, "yes", None):
            with self.assertRaises(DctBlockError):
                DctBlockWeights.encode(smooth(), enabled=bad)

    def test_dct_orthonormal(self):
        C = dct_matrix(16)
        for i in range(16):
            for j in range(16):
                dot = sum(C[i][n] * C[j][n] for n in range(16))
                self.assertAlmostEqual(dot, 1.0 if i == j else 0.0, places=12)

    def test_dct_bad_block(self):
        for bad in (3, 0, True, "16"):
            with self.assertRaises(DctBlockError):
                dct_matrix(bad)

    def test_keep_all_is_near_lossless(self):
        w = smooth()
        enc = DctBlockWeights.encode(w, block=16, keep=16, enabled=True)
        for r in range(len(w)):
            rec = enc.reconstruct_row(r)
            # int8 coefficient quantization only (no discarded energy)
            self.assertLess(max(abs(a - b) for a, b in zip(w[r], rec)), 0.05)
            self.assertLess(enc.residual_norms[r], 0.1)

    def test_parseval_residual_exact(self):
        w = smooth()
        enc = DctBlockWeights.encode(w, block=16, keep=4, enabled=True)
        for r in range(len(w)):
            rec = enc.reconstruct_row(r)
            actual = math.sqrt(sum((a - b) ** 2 for a, b in zip(w[r], rec)))
            self.assertAlmostEqual(actual, enc.residual_norms[r], places=9)

    def test_matvec_matches_reconstructed(self):
        w = smooth()
        enc = DctBlockWeights.encode(w, block=16, keep=4, enabled=True)
        rng = random.Random(1)
        x = [rng.gauss(0, 1) for _ in range(64)]
        y = enc.matvec(x)
        for r in range(len(w)):
            rec = enc.reconstruct_row(r)
            self.assertAlmostEqual(y[r], sum(a * b for a, b in zip(rec, x)), places=9)

    def test_error_bound_holds(self):
        w = smooth()
        enc = DctBlockWeights.encode(w, block=16, keep=2, enabled=True)
        rng = random.Random(2)
        x = [rng.gauss(0, 1) for _ in range(64)]
        y, y_true = enc.matvec(x), [sum(a * b for a, b in zip(row, x)) for row in w]
        xn = math.sqrt(sum(v * v for v in x))
        for r in range(len(w)):
            self.assertLessEqual(abs(y[r] - y_true[r]), enc.error_bound(r, xn) + 1e-9)

    def test_zero_matrix(self):
        enc = DctBlockWeights.encode([[0.0] * 32], block=16, keep=4, enabled=True)
        self.assertEqual(enc.matvec([1.0] * 32), [0.0])
        self.assertEqual(enc.residual_norms, [0.0])

    def test_accounting(self):
        enc = DctBlockWeights.encode(smooth(4, 64), block=16, keep=4, enabled=True)
        # header 16 + codes 4*4*4 + scales 4*4*2 = 16+64+32
        self.assertEqual(enc.stored_bytes(), 112)
        self.assertAlmostEqual(enc.bits_per_weight(), 8 * 112 / 256)

    def test_entry_roundtrip(self):
        enc = DctBlockWeights.encode(smooth(), block=16, keep=4, enabled=True)
        loaded = DctBlockWeights.from_entry(enc.to_entry(), enabled=True)
        x = [0.1 * i for i in range(64)]
        self.assertEqual(loaded.matvec(x), enc.matvec(x))
        self.assertIsNone(loaded.residual_norms)
        with self.assertRaises(DctBlockError):
            loaded.error_bound(0, 1.0)

    def test_entry_tamper_rejected(self):
        enc = DctBlockWeights.encode(smooth(), block=16, keep=4, enabled=True)
        for mutate in (
            lambda e: e.update(shadow=False),
            lambda e: e.update(downloaded_bytes=1),
            lambda e: e.update(kind="other"),
            lambda e: e["codes"][0][0].__setitem__(0, 5),
            lambda e: e["scales"][0].__setitem__(0, -1.0),
            lambda e: e["codes"][0][0].__setitem__(0, 200),
            lambda e: e.update(rows=99),
        ):
            entry = copy.deepcopy(enc.to_entry())
            mutate(entry)
            with self.assertRaises(DctBlockError):
                DctBlockWeights.from_entry(entry, enabled=True)

    def test_invalid_inputs_fail_closed(self):
        bad = [
            ([], {}),
            ([[1.0] * 15], {}),                      # cols % block != 0
            ([[1.0] * 16, [1.0] * 32], {}),          # ragged
            ([[float("nan")] * 16], {}),
            ([[float("inf")] * 16], {}),
            ([[True] * 16], {}),
            (smooth(), {"keep": 0}),
            (smooth(), {"keep": 17}),
            (smooth(), {"block": 3}),
            (smooth(), {"keep": True}),
        ]
        for matrix, kw in bad:
            with self.assertRaises(DctBlockError):
                DctBlockWeights.encode(matrix, enabled=True, **kw)

    def test_matvec_bad_x(self):
        enc = DctBlockWeights.encode(smooth(), enabled=True)
        for x in ([1.0] * 63, [float("nan")] * 64, [True] * 64, "x"):
            with self.assertRaises(DctBlockError):
                enc.matvec(x)

    def test_smooth_beats_iid_relative_error(self):
        rng = random.Random(3)
        iid = [[rng.gauss(0, 1) for _ in range(64)] for _ in range(8)]
        def rel(w):
            enc = DctBlockWeights.encode(w, block=16, keep=4, enabled=True)
            num = sum(n * n for n in enc.residual_norms)
            den = sum(v * v for row in w for v in row)
            return num / den
        self.assertLess(rel(smooth()), rel(iid))


if __name__ == "__main__":
    unittest.main()
