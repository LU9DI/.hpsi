import math
import random
import unittest

from hpsi.latent_kv import LatentKVCodec, LatentKVError


def orthonormal_basis(dim, rank, seed=7):
    rng = random.Random(seed)
    rows = []
    while len(rows) < rank:
        v = [rng.gauss(0, 1) for _ in range(dim)]
        for b in rows:
            d = sum(a * c for a, c in zip(v, b))
            v = [a - d * c for a, c in zip(v, b)]
        n = math.sqrt(sum(a * a for a in v))
        if n > 1e-9:
            rows.append(tuple(a / n for a in v))
    return rows


class LatentKVTest(unittest.TestCase):
    def setUp(self):
        self.basis = orthonormal_basis(32, 6)
        self.codec = LatentKVCodec(self.basis, enabled=True,
                                   max_rel_residual=0.05)

    def test_in_span_vector_exact_latent(self):
        x = [sum(c * b[k] for c, b in zip([1, -2, 3, 0.5, 0, 2],
                                          self.basis))
             for k in range(32)]
        e = self.codec.encode(x)
        self.assertEqual(e.mode, "latent")
        self.assertLess(e.residual_norm, 1e-9)
        for a, b in zip(self.codec.decode(e), x):
            self.assertAlmostEqual(a, b, places=9)

    def test_certificate_equals_real_error(self):
        rng = random.Random(1)
        for _ in range(50):
            x = [rng.gauss(0, 1) for _ in range(32)]
            e = self.codec.encode(x)  # mostly exact fallback here
            real = math.sqrt(sum((a - b) ** 2 for a, b in
                                 zip(x, self.codec.decode(e))))
            self.assertAlmostEqual(real, e.residual_norm, places=9)
            if e.mode == "latent":
                self.assertLessEqual(
                    e.residual_norm,
                    self.codec.max_rel_residual * e.vector_norm + 1e-12)

    def test_over_tolerance_falls_back_exact(self):
        rng = random.Random(2)
        x = [rng.gauss(0, 1) for _ in range(32)]  # isotropic: off-span
        e = self.codec.encode(x)
        self.assertEqual(e.mode, "exact")
        self.assertEqual(e.residual_norm, 0.0)
        self.assertEqual(self.codec.decode(e), tuple(x))

    def test_fallback_disabled_fails_closed(self):
        codec = LatentKVCodec(self.basis, enabled=True,
                              max_rel_residual=0.01,
                              allow_exact_fallback=False)
        rng = random.Random(3)
        with self.assertRaises(LatentKVError):
            codec.encode([rng.gauss(0, 1) for _ in range(32)])

    def test_zero_vector_latent(self):
        e = self.codec.encode([0.0] * 32)
        self.assertEqual((e.mode, e.residual_norm), ("latent", 0.0))

    def test_logit_bound_covers_real_error(self):
        rng = random.Random(4)
        codec = LatentKVCodec(self.basis, enabled=True,
                              max_rel_residual=0.9)
        for _ in range(50):
            x = [rng.gauss(0, 1) for _ in range(32)]
            q = [rng.gauss(0, 1) for _ in range(32)]
            e = codec.encode(x)
            real = abs(sum(a * b for a, b in zip(q, x))
                       - sum(a * b for a, b in
                             zip(q, codec.decode(e)))) / math.sqrt(32)
            self.assertLessEqual(real, codec.logit_error_bound(q, e)
                                 + 1e-12)

    def test_byte_model_includes_basis_and_overhead(self):
        entries = [self.codec.encode([0.0] * 32)] * 100
        plan = self.codec.resident_bytes(entries)
        self.assertEqual(plan["basis_bytes"], 2 * 6 * 32)
        self.assertEqual(plan["stored_bytes"], 100 * (2 * 6 + 8))
        self.assertEqual(plan["fp16_baseline_bytes"], 100 * 64)
        self.assertEqual(plan["dense_materialized"], 0)
        self.assertLess(plan["ratio_vs_fp16"], 0.4)

    def test_short_sequence_basis_amortisation_honest(self):
        # 4 tokens: basis cost makes latent WORSE than fp16. Reported,
        # not hidden.
        plan = self.codec.resident_bytes(
            [self.codec.encode([0.0] * 32)] * 4)
        self.assertGreater(plan["ratio_vs_fp16"], 1.0)

    def test_fail_closed_opt_in_and_tolerance(self):
        with self.assertRaises(LatentKVError):
            LatentKVCodec(self.basis)  # not opted in
        with self.assertRaises(LatentKVError):
            LatentKVCodec(self.basis, enabled=1)  # strict bool only
        for bad in (0.0, 1.0, -0.1, float("nan"), True):
            with self.assertRaises(LatentKVError):
                LatentKVCodec(self.basis, enabled=True,
                              max_rel_residual=bad)

    def test_fail_closed_basis_and_vectors(self):
        with self.assertRaises(LatentKVError):  # not orthonormal
            LatentKVCodec([(1.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
                          enabled=True)
        with self.assertRaises(LatentKVError):  # rank >= dim
            LatentKVCodec(orthonormal_basis(4, 4), enabled=True)
        with self.assertRaises(LatentKVError):
            LatentKVCodec([], enabled=True)
        for bad in ([0.0] * 31, [float("nan")] * 32,
                    [float("inf")] * 32, [True] * 32, "x" * 32):
            with self.assertRaises(LatentKVError):
                self.codec.encode(bad)
        with self.assertRaises(LatentKVError):
            self.codec.decode(object())
        with self.assertRaises(LatentKVError):
            self.codec.resident_bytes([object()])


if __name__ == "__main__":
    unittest.main()
