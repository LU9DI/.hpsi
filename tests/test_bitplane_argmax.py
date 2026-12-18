import dataclasses
import random
import unittest

from hpsi.bitplane_argmax import BitplaneError, BitplaneMatrix, byte_plan


def oracle_argmax(weights, x):
    logits = [sum(w * v for w, v in zip(row, x)) for row in weights]
    return max(range(len(weights)), key=lambda i: (logits[i], -i)), logits


class TestBitplane(unittest.TestCase):
    def test_opt_in_strict(self):
        for bad in (False, 1, "yes", None):
            with self.assertRaises(BitplaneError):
                BitplaneMatrix.encode([[1.0]], enabled=bad)

    def test_matvec_matches_dequantized_oracle(self):
        rng = random.Random(7)
        w = [[rng.gauss(0, 0.1) for _ in range(32)] for _ in range(64)]
        x = [rng.gauss(0, 1) for _ in range(32)]
        m = BitplaneMatrix.encode(w, bits=8, enabled=True)
        got = m.matvec(x)
        # Independent dequantization from stored planes via full read in
        # a second encode of exactly-on-grid values is covered below;
        # here check closeness to fp oracle within certificate bound.
        _, logits = oracle_argmax(w, x)
        bound = m.max_abs_error * sum(abs(v) for v in x)
        for g, o in zip(got, logits):
            self.assertLessEqual(abs(g - o), bound + 1e-9)

    def test_on_grid_bit_identical(self):
        # scale = 0.5/127 not on grid; use peak so scale is a power of 2:
        # bits=4, qmax=7, peak=7.0 -> scale=1.0, integer weights exact.
        w = [[7.0, -3.0, 0.0, 2.0], [1.0, 1.0, -7.0, 0.0]]
        m = BitplaneMatrix.encode(w, bits=4, enabled=True)
        self.assertTrue(m.bit_identical)
        self.assertEqual(m.max_abs_error, 0.0)
        self.assertEqual(m.matvec([1.0, 2.0, 3.0, 4.0]),
                         [7 - 6 + 0 + 8, 1 + 2 - 21 + 0])

    def test_argmax_equals_quantized_oracle_random(self):
        rng = random.Random(11)
        for bits in (4, 8):
            w = [[rng.gauss(0, 0.05) for _ in range(48)] for _ in range(200)]
            m = BitplaneMatrix.encode(w, bits=bits, enabled=True)
            for _ in range(20):
                x = [rng.gauss(0, 1) for _ in range(48)]
                logits = m.matvec(x)
                want = max(range(200), key=lambda i: (logits[i], -i))
                res = m.argmax(x)
                self.assertEqual(res.token_id, want)
                self.assertEqual(res.dense_materialized, 0)
                self.assertEqual(res.downloaded_bytes, 0)

    def test_early_certification_clear_leader(self):
        rng = random.Random(3)
        dim = 64
        w = [[rng.gauss(0, 0.01) for _ in range(dim)] for _ in range(128)]
        x = [rng.gauss(0, 1) for _ in range(dim)]
        w[42] = [0.5 * (1 if v >= 0 else -1) for v in x]  # aligned leader
        m = BitplaneMatrix.encode(w, bits=8, enabled=True)
        res = m.argmax(x)
        self.assertEqual(res.token_id, 42)
        self.assertTrue(res.certified_early)
        self.assertLess(res.planes_read, 8)
        self.assertLess(res.bytes_read_model, res.dense_bytes_fp16_model // 4)

    def test_no_early_certification_tight_margin_reads_all(self):
        # Identical rows: exact tie, smallest id must win, no early stop
        # can certify (rival with smaller id could tie).
        row = [0.1, -0.2, 0.3, 0.05]
        m = BitplaneMatrix.encode([row[:] for _ in range(8)], bits=8, enabled=True)
        res = m.argmax([1.0, 1.0, 1.0, 1.0])
        self.assertEqual(res.token_id, 0)
        self.assertEqual(res.planes_read, 8)
        self.assertFalse(res.certified_early)

    def test_zero_x_tie_smallest_id(self):
        rng = random.Random(5)
        w = [[rng.gauss(0, 1) for _ in range(16)] for _ in range(32)]
        m = BitplaneMatrix.encode(w, bits=8, enabled=True)
        self.assertEqual(m.argmax([0.0] * 16).token_id, 0)

    def test_single_row(self):
        m = BitplaneMatrix.encode([[0.5, -0.5]], bits=4, enabled=True)
        res = m.argmax([1.0, 1.0])
        self.assertEqual(res.token_id, 0)
        self.assertTrue(res.certified_early)
        self.assertEqual(res.planes_read, 1)

    def test_corruption_fail_closed(self):
        m = BitplaneMatrix.encode([[0.1, 0.2], [0.3, 0.4]], bits=8, enabled=True)
        bad_plane = bytes([m.planes[0][0] ^ 0xFF]) + m.planes[0][1:]
        corrupt = dataclasses.replace(m, planes=(bad_plane,) + m.planes[1:])
        with self.assertRaises(BitplaneError):
            corrupt.argmax([1.0, 1.0])
        truncated = dataclasses.replace(m, planes=(m.planes[0][:-1],) + m.planes[1:])
        with self.assertRaises(BitplaneError):
            truncated.matvec([1.0, 1.0])
        bad_scale = dataclasses.replace(m, scales=(-1.0, 1.0))
        with self.assertRaises(BitplaneError):
            bad_scale.argmax([1.0, 1.0])

    def test_invalid_inputs(self):
        for w in ([], [[]], [[1.0], [1.0, 2.0]], [[float("nan")]],
                  [[float("inf")]], [[True]], [["x"]]):
            with self.assertRaises(BitplaneError):
                BitplaneMatrix.encode(w, enabled=True)
        with self.assertRaises(BitplaneError):
            BitplaneMatrix.encode([[1.0]], bits=1, enabled=True)
        with self.assertRaises(BitplaneError):
            BitplaneMatrix.encode([[1.0]], bits=17, enabled=True)
        m = BitplaneMatrix.encode([[0.1, 0.2]], enabled=True)
        for x in ([1.0], [1.0, float("nan")], [1.0, True], "ab"):
            with self.assertRaises(BitplaneError):
                m.argmax(x)

    def test_certificate_honest(self):
        rng = random.Random(9)
        w = [[rng.gauss(0, 0.1) for _ in range(32)] for _ in range(32)]
        m = BitplaneMatrix.encode(w, bits=4, enabled=True)
        self.assertFalse(m.bit_identical)
        self.assertGreater(m.max_abs_error, 0)
        # half-step bound per row: err <= scale/2
        self.assertLessEqual(m.max_abs_error, max(m.scales) / 2 + 1e-12)

    def test_byte_plan_formula(self):
        plan = byte_plan(151936, 3584, 4, 2)
        self.assertEqual(plan["plane_bytes"], 151936 * 3584 // 8)
        self.assertEqual(plan["dense_bytes_fp16_model"], 151936 * 3584 * 2)
        self.assertLess(plan["bytes_read_model"], plan["dense_bytes_fp16_model"] // 7)
        with self.assertRaises(BitplaneError):
            byte_plan(10, 10, 4, 5)


if __name__ == "__main__":
    unittest.main()
