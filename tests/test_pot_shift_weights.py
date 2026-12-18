"""Tests for hpsi_pot_shift_weights (stdlib unittest, synthetic only)."""
import copy
import math
import random
import unittest

from hpsi.pot_shift_weights import (
    HEADER_BYTES, PotShiftError, PotShiftWeights, level_of_code)


def enc(matrix, **kw):
    kw.setdefault("enabled", True)
    return PotShiftWeights.encode(matrix, **kw)


class TestPotShift(unittest.TestCase):
    def test_opt_in_strict(self):
        m = [[0.5] * 32]
        for bad in (False, 1, "yes", None):
            with self.assertRaises(PotShiftError):
                PotShiftWeights.encode(m, enabled=bad)
        with self.assertRaises(PotShiftError):
            PotShiftWeights.encode(m)  # default disabled
        entry = enc(m).to_entry()
        with self.assertRaises(PotShiftError):
            PotShiftWeights.from_entry(entry, enabled=1)

    def test_levels_and_invalid_code(self):
        self.assertEqual(level_of_code(0, 4), 0.0)
        self.assertEqual(level_of_code(1, 4), 1.0)
        self.assertEqual(level_of_code(7, 4), 2.0 ** -6)
        self.assertEqual(level_of_code(8, 4), -1.0)
        self.assertEqual(level_of_code(14, 4), -(2.0 ** -6))
        self.assertEqual(level_of_code(3, 3), 0.25)
        for code, bits in ((15, 4), (7, 3), (-1, 4), (True, 4), (1, 5)):
            with self.assertRaises(PotShiftError):
                level_of_code(code, bits)

    def test_exact_pot_matrix_reconstructs_exactly(self):
        row = [1.0, -0.5, 0.25, 0.0, -0.125, 0.0625, -1.0, 0.5] * 4
        e = enc([row], group=32)
        self.assertEqual(e.reconstruct_row(0), row)
        self.assertEqual(e.residual_norms, [0.0])
        self.assertEqual(e.downloaded_bytes, 0)

    def test_tie_resolves_to_smaller_magnitude(self):
        # peak 1.0 -> scale 1.0; 0.75 ties 1.0 vs 0.5 -> picks 0.5.
        row = [1.0, 0.75, -0.75] + [0.0] * 29
        e = enc([row], group=32)
        rec = e.reconstruct_row(0)
        self.assertEqual(rec[1], 0.5)
        self.assertEqual(rec[2], -0.5)

    def test_zero_group_and_small_values_zeroed(self):
        row = [0.0] * 32 + [1.0] + [1e-4] * 31  # below half of 2**-6
        e = enc([row], group=32)
        rec = e.reconstruct_row(0)
        self.assertEqual(rec[:32], [0.0] * 32)
        self.assertEqual(rec[32], 1.0)
        self.assertEqual(rec[33:], [0.0] * 31)

    def test_matvec_equals_reconstructed_dot(self):
        rng = random.Random(7)
        w = [[rng.gauss(0, 1) for _ in range(64)] for _ in range(8)]
        x = [rng.gauss(0, 1) for _ in range(64)]
        e = enc(w, group=32)
        y = e.matvec(x)
        for r in range(8):
            ref = sum(a * b for a, b in zip(e.reconstruct_row(r), x))
            self.assertAlmostEqual(y[r], ref, places=12)

    def test_op_counts_and_stored_bytes(self):
        rng = random.Random(3)
        w = [[rng.gauss(0, 1) for _ in range(256)] for _ in range(64)]
        e = enc(w, bits=4, group=32)
        self.assertEqual(e.stored_bytes(), HEADER_BYTES + 8192 + 1024)
        self.assertAlmostEqual(e.bits_per_weight(), 4.5078125)
        ops = e.op_counts()
        self.assertEqual(ops["scale_multiplies"], 64 * 8)
        self.assertEqual(ops["dense_multiplies_baseline"], 64 * 256)
        self.assertEqual(ops["shift_adds"], e.nonzero_codes())
        self.assertLessEqual(ops["shift_adds"], 64 * 256)

    def test_residual_certificate_exact_and_bound(self):
        rng = random.Random(11)
        w = [[rng.gauss(0, 1) for _ in range(64)] for _ in range(4)]
        x = [rng.gauss(0, 1) for _ in range(64)]
        e = enc(w, group=16)
        xnorm = math.sqrt(sum(v * v for v in x))
        for r in range(4):
            actual = math.sqrt(sum((a - b) ** 2 for a, b in
                                   zip(w[r], e.reconstruct_row(r))))
            self.assertAlmostEqual(actual, e.residual_norms[r], places=12)
            err = abs(sum(a * b for a, b in zip(w[r], x)) - e.matvec(x)[r])
            self.assertLessEqual(err, e.residual_norms[r] * xnorm + 1e-12)

    def test_entry_roundtrip(self):
        rng = random.Random(5)
        w = [[rng.gauss(0, 1) for _ in range(64)] for _ in range(3)]
        x = [rng.gauss(0, 1) for _ in range(64)]
        e = enc(w, group=32)
        restored = PotShiftWeights.from_entry(e.to_entry(), enabled=True)
        self.assertEqual(restored.matvec(x), e.matvec(x))
        self.assertEqual(restored.stored_bytes(), e.stored_bytes())
        self.assertEqual(restored.residual_norms, [])  # cert not stored

    def test_entry_tampering_rejected(self):
        e = enc([[0.5, -0.25] + [0.0] * 30], group=32)
        base = e.to_entry()
        mutations = [
            lambda d: d.update(kind="other"),
            lambda d: d.update(version=2),
            lambda d: d.update(shadow=False),
            lambda d: d.update(downloaded_bytes=1),
            lambda d: d["codes"][0].__setitem__(0, 15),   # invalid code
            lambda d: d["codes"][0].__setitem__(0, True),  # bool code
            lambda d: d["scales"][0].__setitem__(0, -1.0),
            lambda d: d["scales"][0].__setitem__(0, 0.1),  # not fp16
            lambda d: d["scales"][0].__setitem__(0, 0.0),  # zero w/ codes
            lambda d: d.update(checksum="0" * 64),
            lambda d: d.update(rows=2),
        ]
        for mutate in mutations:
            entry = copy.deepcopy(base)
            mutate(entry)
            with self.assertRaises(PotShiftError):
                PotShiftWeights.from_entry(entry, enabled=True)

    def test_invalid_inputs_fail_closed(self):
        bad = [
            ([[0.5] * 31], {}),                      # cols % group != 0
            ([[0.5] * 32, [0.5] * 64], {}),           # ragged
            ([[float("nan")] + [0.0] * 31], {}),
            ([[float("inf")] + [0.0] * 31], {}),
            ([[True] + [0.0] * 31], {}),
            ([], {}),
            ([[0.5] * 32], {"bits": 5}),
            ([[0.5] * 32], {"bits": True}),
            ([[0.5] * 32], {"group": 24}),
            ([[1e-9] + [0.0] * 31], {}),              # fp16 scale underflow
            ([[1e9] + [0.0] * 31], {}),               # fp16 scale overflow
        ]
        for matrix, kw in bad:
            with self.assertRaises(PotShiftError):
                enc(matrix, **kw)

    def test_matvec_invalid_x(self):
        e = enc([[0.5] * 32], group=32)
        for x in ([0.0] * 31, [float("nan")] * 32, [True] * 32, "x"):
            with self.assertRaises(PotShiftError):
                e.matvec(x)

    def test_bits3(self):
        row = [1.0, -0.5, 0.25, 0.0] * 8
        e = enc([row], bits=3, group=32)
        self.assertEqual(e.reconstruct_row(0), row)
        self.assertEqual(e.stored_bytes(), HEADER_BYTES + 12 + 2)

    def test_reconstruct_row_index(self):
        e = enc([[0.5] * 32], group=32)
        for r in (-1, 1, True, "0"):
            with self.assertRaises(PotShiftError):
                e.reconstruct_row(r)


if __name__ == "__main__":
    unittest.main()
