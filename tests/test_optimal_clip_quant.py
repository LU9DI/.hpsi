"""Tests for hpsi_optimal_clip_quant (stdlib unittest, synthetic only)."""

import math
import random
import struct
import unittest

from hpsi.optimal_clip_quant import (
    OptimalClipQuantError,
    candidate_alphas,
    decode_matrix,
    encode_matrix,
    encoded_size,
    matvec,
)


def gauss_matrix(rows, cols, seed, sigma=0.02, outlier_p=0.0, outlier_x=10.0):
    rng = random.Random(seed)
    out = []
    for _ in range(rows):
        row = []
        for _ in range(cols):
            v = rng.gauss(0.0, sigma)
            if outlier_p and rng.random() < outlier_p:
                v *= outlier_x
            row.append(v)
        out.append(row)
    return out


class TestOptimalClipQuant(unittest.TestCase):
    def test_opt_in_strict_everywhere(self):
        blob, _ = encode_matrix([[0.1, -0.2]], enabled=True)
        for bad in (False, 1, "yes", None):
            with self.assertRaises(OptimalClipQuantError):
                encode_matrix([[0.1]], enabled=bad)
            with self.assertRaises(OptimalClipQuantError):
                decode_matrix(blob, enabled=bad)
            with self.assertRaises(OptimalClipQuantError):
                matvec(blob, [1.0, 1.0], enabled=bad)
            with self.assertRaises(OptimalClipQuantError):
                candidate_alphas(enabled=bad)
            with self.assertRaises(OptimalClipQuantError):
                encoded_size(2, 2, 4, 64, enabled=bad)

    def test_alpha_grid(self):
        alphas = candidate_alphas(0.5, 26, enabled=True)
        self.assertEqual(len(alphas), 26)
        self.assertEqual(alphas[0], 0.5)
        self.assertEqual(alphas[-1], 1.0)
        self.assertEqual(candidate_alphas(1.0, 26, enabled=True), [1.0])
        for bad in (0.0, 0.01, 1.01, float("nan")):
            with self.assertRaises(OptimalClipQuantError):
                candidate_alphas(bad, 26, enabled=True)
        for bad in (1, 202, 2.5, True):
            with self.assertRaises(OptimalClipQuantError):
                candidate_alphas(0.5, bad, enabled=True)

    def test_roundtrip_matvec_and_bytes_all_bits(self):
        matrix = gauss_matrix(8, 130, seed=7)  # cols not multiple of group
        rng = random.Random(8)
        x = [rng.gauss(0.0, 1.0) for _ in range(130)]
        for bits in range(2, 9):
            blob, report = encode_matrix(matrix, bits=bits, group_size=64,
                                         enabled=True)
            self.assertEqual(len(blob), report["encoded_bytes"])
            self.assertEqual(len(blob),
                             encoded_size(8, 130, bits, 64, enabled=True))
            decoded = decode_matrix(blob, enabled=True)
            self.assertEqual(len(decoded), 8)
            self.assertTrue(all(len(r) == 130 for r in decoded))
            expected = [math.fsum(d * xv for d, xv in zip(row, x))
                        for row in decoded]
            self.assertEqual(matvec(blob, x, enabled=True), expected)

    def test_never_worse_than_minmax_in_sample_same_bytes(self):
        for name, matrix in [
            ("gauss", gauss_matrix(16, 256, seed=11)),
            ("outlier", gauss_matrix(16, 256, seed=12, outlier_p=0.01)),
            ("uniform", [[random.Random(13 + r).uniform(-1, 1)
                          for _ in range(256)] for r in range(16)]),
        ]:
            for bits in (3, 4, 8):
                clip_blob, clip = encode_matrix(matrix, bits=bits,
                                                enabled=True)
                mm_blob, mm = encode_matrix(matrix, bits=bits,
                                            alpha_min=1.0, enabled=True)
                self.assertLessEqual(clip["mse"], mm["mse"], (name, bits))
                self.assertEqual(len(clip_blob), len(mm_blob))
                self.assertTrue(all(0.5 <= a <= 1.0
                                    for a in clip["alphas"]))

    def test_clipping_actually_helps_heavy_tail_and_clips(self):
        matrix = gauss_matrix(16, 256, seed=21, outlier_p=0.01)
        _, clip = encode_matrix(matrix, bits=4, enabled=True)
        _, mm = encode_matrix(matrix, bits=4, alpha_min=1.0, enabled=True)
        self.assertLess(clip["mse"], 0.95 * mm["mse"])
        self.assertGreater(clip["clipped_count"], 0)
        self.assertLess(clip["mean_alpha"], 1.0)
        # Honest trade: worst single-weight error grows when clipping.
        self.assertGreater(clip["max_abs_error"], mm["max_abs_error"])

    def test_zero_and_constant_exact(self):
        blob, report = encode_matrix([[0.0] * 64, [0.0] * 64], enabled=True)
        self.assertEqual(decode_matrix(blob, enabled=True),
                         [[0.0] * 64, [0.0] * 64])
        self.assertEqual(report["mse"], 0.0)
        self.assertEqual(report["clipped_count"], 0)
        blob, report = encode_matrix([[0.25] * 64], bits=4, enabled=True)
        decoded = decode_matrix(blob, enabled=True)
        self.assertTrue(all(abs(v - 0.25) < 1e-7 for v in decoded[0]))
        self.assertEqual(report["clipped_count"], 0)

    def test_weighted_objective_changes_choice(self):
        # Even columns tiny, odd columns large: weighting even columns
        # hard should push alpha down vs the unweighted search.
        rng = random.Random(31)
        matrix = [[rng.gauss(0, 0.05) if c % 2 == 0 else rng.gauss(0, 1.0)
                   for c in range(256)] for _ in range(8)]
        weights = [10000.0 if c % 2 == 0 else 1.0 for c in range(256)]
        plain_blob, plain = encode_matrix(matrix, bits=4, enabled=True)
        weighted_blob, weighted = encode_matrix(
            matrix, bits=4, column_weights=weights, enabled=True)
        self.assertLess(weighted["mean_alpha"], plain["mean_alpha"])

        def weighted_mse(blob):
            decoded = decode_matrix(blob, enabled=True)
            return math.fsum(
                weights[c] * (matrix[r][c] - decoded[r][c]) ** 2
                for r in range(8) for c in range(256)) / (8 * 256)

        self.assertLess(weighted_mse(weighted_blob),
                        weighted_mse(plain_blob))

    def test_determinism(self):
        matrix = gauss_matrix(8, 256, seed=41)
        blob1, rep1 = encode_matrix(matrix, enabled=True)
        blob2, rep2 = encode_matrix(matrix, enabled=True)
        self.assertEqual(blob1, blob2)
        self.assertEqual(rep1["alphas"], rep2["alphas"])

    def test_invalid_inputs_fail_closed(self):
        bad_matrices = [[], [[]], [[1.0], [1.0, 2.0]],
                        [[float("nan")]], [[float("inf")]], [[True]],
                        [["x"]], "nope"]
        for bad in bad_matrices:
            with self.assertRaises(OptimalClipQuantError):
                encode_matrix(bad, enabled=True)
        for kwargs in ({"bits": 1}, {"bits": 9}, {"bits": True},
                       {"group_size": 0}, {"group_size": -1}):
            with self.assertRaises(OptimalClipQuantError):
                encode_matrix([[0.1, 0.2]], enabled=True, **kwargs)
        for bad_weights in ([1.0], [1.0, -1.0], [0.0, 0.0],
                            [float("nan"), 1.0]):
            with self.assertRaises(OptimalClipQuantError):
                encode_matrix([[0.1, 0.2]], column_weights=bad_weights,
                              enabled=True)

    def test_corrupt_blobs_fail_closed(self):
        matrix = gauss_matrix(4, 65, seed=51)
        blob, _ = encode_matrix(matrix, bits=4, group_size=64, enabled=True)
        cases = {
            "bad_magic": b"XXXX" + blob[4:],
            "truncated": blob[:-1],
            "trailing": blob + b"\x00",
            "empty": b"",
            "not_bytes": "OCQ1....",
        }
        # Nonzero padding: 4x65 codes * 4 bits = 1040 bits = 130 B exact,
        # so use bits=3 (780 bits -> 98 B, 4 padding bits) instead.
        blob3, _ = encode_matrix(matrix, bits=3, group_size=64, enabled=True)
        cases["padding"] = blob3[:-1] + bytes([blob3[-1] | 0xF0])
        cases["invalid_code"] = blob3[:-1] + bytes(
            [(blob3[-1] & 0xF8) | 0x07])  # last code value 7 == 2**3-1
        for name, bad in cases.items():
            with self.assertRaises(OptimalClipQuantError, msg=name):
                decode_matrix(bad, enabled=True)
        # Corrupt a scale to NaN (header: magic4+rows1+cols1+bits1+gs1+ng1).
        nan_blob = bytearray(blob)
        nan_blob[9:13] = struct.pack("<f", float("nan"))
        with self.assertRaises(OptimalClipQuantError):
            decode_matrix(bytes(nan_blob), enabled=True)
        # Zero scale over nonzero codes.
        zero_blob = bytearray(blob)
        zero_blob[9:13] = struct.pack("<f", 0.0)
        with self.assertRaises(OptimalClipQuantError):
            decode_matrix(bytes(zero_blob), enabled=True)
        # ngroups lie.
        lie = bytearray(blob)
        lie[8] = lie[8] + 1
        with self.assertRaises(OptimalClipQuantError):
            decode_matrix(bytes(lie), enabled=True)

    def test_matvec_input_validation(self):
        blob, _ = encode_matrix([[0.1, -0.2, 0.3]], enabled=True)
        for bad_x in ([1.0], [1.0, float("nan"), 1.0], "abc"):
            with self.assertRaises(OptimalClipQuantError):
                matvec(blob, bad_x, enabled=True)


if __name__ == "__main__":
    unittest.main()
