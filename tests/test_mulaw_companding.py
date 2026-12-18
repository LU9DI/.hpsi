"""Tests for hpsi_mulaw_companding (night94). Stdlib unittest only."""

import math
import random
import unittest

from hpsi.mulaw_companding import (
    MU_GRID,
    EncodedBlock,
    bits_per_weight,
    build_lut,
    compand,
    decode_block,
    encode_block,
    encode_tensor,
    expand,
    matvec_codes,
    select_mu,
)


class TestOptInFailClosed(unittest.TestCase):
    def test_disabled_by_default(self):
        with self.assertRaises(ValueError):
            encode_block([0.1, -0.2], 4, 3.0)
        with self.assertRaises(ValueError):
            build_lut(4, 3.0)
        with self.assertRaises(ValueError):
            select_mu([0.0] * 64, 4)

    def test_enabled_must_be_exact_true(self):
        for bad in (1, "true", None):
            with self.assertRaises(ValueError):
                encode_block([0.1], 4, 3.0, enabled=bad)

    def test_invalid_inputs(self):
        for bits in (0, 1, 7, 4.0, True):
            with self.assertRaises(ValueError):
                encode_block([0.1], bits, 3.0, enabled=True)
        for mu in (-1.0, math.inf, math.nan, "3", True):
            with self.assertRaises(ValueError):
                encode_block([0.1], 4, mu, enabled=True)
        for vals in ([], [math.inf], [math.nan], [True], "abc"):
            with self.assertRaises(ValueError):
                encode_block(vals, 4, 3.0, enabled=True)

    def test_tensor_rejects_off_grid_mu_and_ragged_rows(self):
        with self.assertRaises(ValueError):
            encode_tensor([[0.1, 0.2]], 4, 4.0, enabled=True)  # not in grid
        with self.assertRaises(ValueError):
            encode_tensor([[0.1], [0.1, 0.2]], 4, 3.0, enabled=True)
        with self.assertRaises(ValueError):
            encode_tensor([], 4, 3.0, enabled=True)

    def test_matvec_rejects_bad_x_and_corrupt_codes(self):
        t = encode_tensor([[0.5, -0.5]], 4, 3.0, block_size=2, enabled=True)
        with self.assertRaises(ValueError):
            matvec_codes(t, [1.0], enabled=True)
        with self.assertRaises(ValueError):
            matvec_codes(t, [1.0, math.inf], enabled=True)
        bad_block = EncodedBlock(codes=(99, 0), scale=1.0, bits=4, mu=3.0)
        with self.assertRaises(ValueError):
            decode_block(bad_block, enabled=True)


class TestCompandingMath(unittest.TestCase):
    def test_mu_zero_is_identity(self):
        for v in (-1.0, -0.37, 0.0, 0.42, 1.0):
            self.assertEqual(compand(v, 0.0), v)
            self.assertEqual(expand(v, 0.0), v)

    def test_round_trip_and_endpoints(self):
        for mu in (0.5, 3.0, 31.0):
            self.assertAlmostEqual(compand(1.0, mu), 1.0, places=12)
            self.assertAlmostEqual(compand(-1.0, mu), -1.0, places=12)
            self.assertEqual(compand(0.0, mu), 0.0)
            for v in (-0.9, -0.1, 0.05, 0.5, 0.99):
                self.assertAlmostEqual(expand(compand(v, mu), mu), v, places=12)

    def test_codes_denser_near_zero(self):
        lut = build_lut(4, 7.0, enabled=True)
        self.assertEqual(len(lut), 16)
        gaps = [lut[i + 1] - lut[i] for i in range(len(lut) - 1)]
        center = gaps[len(gaps) // 2]
        self.assertLess(center, gaps[0])  # finer resolution near zero
        self.assertLess(center, gaps[-1])
        uniform = build_lut(4, 0.0, enabled=True)
        ugaps = [uniform[i + 1] - uniform[i] for i in range(len(uniform) - 1)]
        self.assertTrue(all(abs(g - ugaps[0]) < 1e-12 for g in ugaps))

    def test_lut_monotonic_and_symmetric(self):
        for mu in MU_GRID:
            lut = build_lut(4, mu, enabled=True)
            self.assertTrue(all(lut[i] < lut[i + 1] for i in range(len(lut) - 1)))
            for i, v in enumerate(lut):
                self.assertAlmostEqual(v, -lut[len(lut) - 1 - i], places=12)


class TestEncodeDecode(unittest.TestCase):
    def test_zero_block(self):
        block = encode_block([0.0] * 8, 4, 3.0, enabled=True)
        self.assertEqual(block.scale, 0.0)
        decoded = decode_block(block, enabled=True)
        self.assertEqual(decoded, [0.0] * 8)

    def test_extremes_exact(self):
        block = encode_block([2.0, -2.0], 4, 7.0, enabled=True)
        self.assertEqual(decode_block(block, enabled=True), [2.0, -2.0])

    def test_gaussian_mse_beats_uniform_same_bits(self):
        rng = random.Random(94)
        vals = [rng.gauss(0, 1) for _ in range(6400)]

        def mse(mu):
            total = 0.0
            for i in range(0, len(vals), 64):
                chunk = vals[i : i + 64]
                dec = decode_block(
                    encode_block(chunk, 4, mu, enabled=True), enabled=True
                )
                total += sum((a - b) ** 2 for a, b in zip(chunk, dec))
            return total / len(vals)

        self.assertLess(mse(1.0), mse(0.0) * 0.92)


class TestSelectMuGuard(unittest.TestCase):
    def test_accepts_on_laplace(self):
        rng = random.Random(7)
        vals = []
        for _ in range(6400):
            u = rng.random() - 0.5
            vals.append(-math.copysign(math.log(1 - 2 * abs(u)), u) / math.sqrt(2))
        mu, report = select_mu(vals, 4, enabled=True)
        self.assertTrue(report["accepted"])
        self.assertGreater(mu, 0.0)

    def test_refuses_on_uniform_and_bimodal(self):
        rng = random.Random(11)
        uniform = [rng.uniform(-1.7, 1.7) for _ in range(6400)]
        mu, report = select_mu(uniform, 4, enabled=True)
        self.assertEqual(mu, 0.0)
        self.assertFalse(report["accepted"])
        bimodal = [
            rng.gauss(2.0 if rng.random() < 0.5 else -2.0, 0.3)
            for _ in range(6400)
        ]
        mu, report = select_mu(bimodal, 4, enabled=True)
        self.assertEqual(mu, 0.0)
        self.assertFalse(report["accepted"])

    def test_calibration_too_small(self):
        with self.assertRaises(ValueError):
            select_mu([0.1] * 10, 4, block_size=64, enabled=True)


class TestMatvec(unittest.TestCase):
    def test_matches_dense_dequant_reference(self):
        rng = random.Random(3)
        rows = [[rng.gauss(0, 1) for _ in range(130)] for _ in range(9)]
        x = [rng.gauss(0, 1) for _ in range(130)]
        t = encode_tensor(rows, 4, 3.0, block_size=64, enabled=True)
        result = matvec_codes(t, x, enabled=True)
        self.assertEqual(result["dense_materialized"], 0)
        self.assertEqual(result["lut_entries"], 16)
        # Reference: dequantize block by block (test-only materialization).
        blocks_per_row = math.ceil(130 / 64)
        for r in range(9):
            dense_row = []
            for b in range(blocks_per_row):
                dense_row.extend(
                    decode_block(t.blocks[r * blocks_per_row + b], enabled=True)
                )
            ref = sum(w * xi for w, xi in zip(dense_row, x))
            self.assertAlmostEqual(result["y"][r], ref, places=9)

    def test_bits_per_weight_accounting(self):
        t = encode_tensor([[0.1] * 128], 4, 3.0, block_size=64, enabled=True)
        # 4 bits/code + 2 fp16 scales + 4-bit mu index over 128 weights.
        self.assertAlmostEqual(
            bits_per_weight(t, enabled=True), (128 * 4 + 2 * 16 + 4) / 128
        )


if __name__ == "__main__":
    unittest.main()
