"""Tests for hpsi_rounding_optimized_quant (stdlib unittest, synthetic)."""

import math
import random
import struct
import unittest

from hpsi.rounding_optimized_quant import (
    RoundingOptimizedQuantError,
    decode_weights,
    encode,
    matvec,
)


def make(rows=32, cols=128, seed=7):
    rng = random.Random(seed)
    channel_scale = [math.exp(rng.gauss(0.0, 0.7)) for _ in range(cols)]
    weights = [
        [rng.gauss(0.0, channel_scale[c]) for c in range(cols)] for _ in range(rows)
    ]
    return weights


def activations(n, cols, seed):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        z = [rng.gauss(0, 1) for _ in range(16)]
        out.append(
            [
                sum(z[k] * math.sin((c + 1) * (k + 1)) for k in range(16)) / 4.0
                + 0.5 * rng.gauss(0, 1)
                for c in range(cols)
            ]
        )
    return out


def output_mse(weights, decoded, samples):
    total = 0.0
    for x in samples:
        for r in range(len(weights)):
            exact = sum(weights[r][c] * x[c] for c in range(len(x)))
            approx = sum(decoded[r][c] * x[c] for c in range(len(x)))
            total += (exact - approx) ** 2
    return total / (len(samples) * len(weights))


class TestOptInAndValidation(unittest.TestCase):
    def test_enabled_must_be_exactly_true(self):
        m = [[1.0, -2.0]]
        for bad in (False, 1, "yes", None):
            with self.assertRaises(RoundingOptimizedQuantError):
                encode(m, optimize=False, enabled=bad)
        blob, _ = encode(m, optimize=False, enabled=True)
        with self.assertRaises(RoundingOptimizedQuantError):
            decode_weights(blob)
        with self.assertRaises(RoundingOptimizedQuantError):
            matvec(blob, [1.0, 1.0], enabled=1)

    def test_optimize_requires_calibration(self):
        with self.assertRaises(RoundingOptimizedQuantError):
            encode(make(4, 32), enabled=True)

    def test_invalid_inputs(self):
        m = make(4, 32)
        cal = activations(16, 32, 1)
        for kwargs in (
            {"bits": 1},
            {"bits": 9},
            {"group_size": 0},
            {"max_passes": 0},
            {"optimize": 1},
        ):
            with self.assertRaises(RoundingOptimizedQuantError):
                encode(m, calibration=cal, enabled=True, **kwargs)
        with self.assertRaises(RoundingOptimizedQuantError):
            encode([[1.0, float("nan")]], optimize=False, enabled=True)
        with self.assertRaises(RoundingOptimizedQuantError):
            encode([[1.0], [1.0, 2.0]], optimize=False, enabled=True)
        with self.assertRaises(RoundingOptimizedQuantError):
            encode(m, calibration=activations(8, 31, 1), enabled=True)
        with self.assertRaises(RoundingOptimizedQuantError):
            encode(m, calibration=[[0.0] * 32] * 4, enabled=True)
        with self.assertRaises(RoundingOptimizedQuantError):
            encode([[0.1] * 1025], optimize=False, enabled=True)


class TestOptimization(unittest.TestCase):
    def test_objective_never_worse_and_bytes_identical_to_rtn(self):
        m = make(32, 128)
        cal = activations(256, 128, 1)
        blob_opt, rep_opt = encode(m, calibration=cal, bits=4, enabled=True)
        blob_rtn, rep_rtn = encode(
            m, calibration=cal, optimize=False, bits=4, enabled=True
        )
        self.assertEqual(len(blob_opt), len(blob_rtn))
        self.assertLessEqual(
            rep_opt["calibration_objective_final"],
            rep_opt["calibration_objective_rtn"],
        )
        self.assertGreater(rep_opt["flips"], 0)
        self.assertEqual(rep_rtn["flips"], 0)

    def test_held_out_output_error_improves(self):
        m = make(32, 128)
        cal = activations(256, 128, 1)
        held = activations(256, 128, 2)
        blob_opt, _ = encode(m, calibration=cal, bits=4, enabled=True)
        blob_rtn, _ = encode(m, optimize=False, bits=4, enabled=True)
        mse_opt = output_mse(m, decode_weights(blob_opt, enabled=True), held)
        mse_rtn = output_mse(m, decode_weights(blob_rtn, enabled=True), held)
        self.assertLess(mse_opt, 0.8 * mse_rtn)

    def test_deterministic(self):
        m = make(8, 64)
        cal = activations(64, 64, 3)
        a, _ = encode(m, calibration=cal, enabled=True)
        b, _ = encode(m, calibration=cal, enabled=True)
        self.assertEqual(a, b)

    def test_zero_matrix(self):
        blob, rep = encode(
            [[0.0] * 10] * 3, calibration=activations(8, 10, 1), enabled=True
        )
        self.assertEqual(rep["weight_mse"], 0.0)
        self.assertEqual(matvec(blob, [1.0] * 10, enabled=True), [0.0, 0.0, 0.0])


class TestRoundTripAndFailClosed(unittest.TestCase):
    def test_matvec_matches_decoded_oracle(self):
        for bits in (2, 3, 4, 8):
            for group_size in (1, 16, 64, 200):
                m = make(8, 130)
                cal = activations(64, 130, 1)
                blob, _ = encode(
                    m, calibration=cal, bits=bits, group_size=group_size, enabled=True
                )
                decoded = decode_weights(blob, enabled=True)
                rng = random.Random(3)
                x = [rng.gauss(0, 1) for _ in range(130)]
                got = matvec(blob, x, enabled=True)
                for r in range(8):
                    oracle = sum(decoded[r][c] * x[c] for c in range(130))
                    self.assertAlmostEqual(got[r], oracle, places=9)

    def test_corrupt_blobs_rejected(self):
        m = make(4, 32)
        blob, _ = encode(m, optimize=False, bits=4, group_size=16, enabled=True)
        with self.assertRaises(RoundingOptimizedQuantError):
            decode_weights(b"XXXX" + blob[4:], enabled=True)
        with self.assertRaises(RoundingOptimizedQuantError):
            decode_weights(blob[:-1], enabled=True)
        with self.assertRaises(RoundingOptimizedQuantError):
            decode_weights(blob + b"\x00", enabled=True)
        header_len = 4 + 1 + 1 + 1 + 1  # magic+rows+cols+bits+group
        bad = bytearray(blob)
        bad[header_len : header_len + 4] = struct.pack("<f", float("nan"))
        with self.assertRaises(RoundingOptimizedQuantError):
            decode_weights(bytes(bad), enabled=True)
        with self.assertRaises(RoundingOptimizedQuantError):
            matvec(blob, [1.0] * 31, enabled=True)
        with self.assertRaises(RoundingOptimizedQuantError):
            matvec(blob, [float("inf")] * 32, enabled=True)


if __name__ == "__main__":
    unittest.main()
