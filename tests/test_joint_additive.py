"""Feature 008: jointly trained additive quantization.

Origem: converge 003/006 ("jointly trained additive quantization ...
remain the open follow-ups") + docs/ideas-inventory-2026-12-11.md
(item 2 dos próximos passos). Sintético apenas; nenhum fixture real.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    from hpsi import codec
except ImportError:  # NumPy is an optional bench dependency
    np = None


def _mse(w, rep) -> float:
    return float(((codec.decode_additive_reference(rep) - w) ** 2).mean())


@unittest.skipIf(np is None, "numpy not installed")
class JointAdditiveTests(unittest.TestCase):
    def setUp(self):
        self.w = codec.generate_matrix(128, 256, seed=7)
        self.x = codec.generate_inputs(8, 256, seed=9)

    def _greedy(self, stages=2):
        cb = codec.train_additive_codebooks(
            self.w, stages=stages, sample_size=4096, iterations=5)
        return codec.encode_additive(self.w, cb)

    def test_joint_never_worse_and_same_rate(self):
        for stages in (2, 4):
            greedy = self._greedy(stages)
            joint = codec.refine_additive_joint(self.w, greedy, passes=3)
            self.assertLessEqual(_mse(self.w, joint), _mse(self.w, greedy))
            self.assertEqual(joint.codes.shape, greedy.codes.shape)
            self.assertEqual(joint.codes.nbytes, greedy.codes.nbytes)
            self.assertEqual(joint.codebooks.nbytes, greedy.codebooks.nbytes)
            self.assertEqual(joint.shape, greedy.shape)
            self.assertEqual(joint.dim, greedy.dim)

    def test_joint_actually_improves_on_synthetic(self):
        greedy = self._greedy(2)
        joint = codec.refine_additive_joint(self.w, greedy, passes=3)
        # Ganho medido ~5% neste tamanho; exige só melhora estrita
        # para não transformar ruído de plataforma em flake.
        self.assertLess(_mse(self.w, joint), _mse(self.w, greedy))

    def test_more_passes_never_worse(self):
        greedy = self._greedy(2)
        one = codec.refine_additive_joint(self.w, greedy, passes=1)
        three = codec.refine_additive_joint(self.w, one, passes=2)
        self.assertLessEqual(_mse(self.w, three), _mse(self.w, one) + 1e-15)

    def test_deterministic(self):
        greedy = self._greedy(2)
        a = codec.refine_additive_joint(self.w, greedy, passes=2)
        b = codec.refine_additive_joint(self.w, greedy, passes=2)
        self.assertTrue(np.array_equal(a.codes, b.codes))
        self.assertTrue(np.array_equal(a.codebooks, b.codebooks))

    def test_kernel_matches_decoded_reference(self):
        joint = codec.refine_additive_joint(self.w, self._greedy(2), passes=2)
        y = codec.additive_lookup_kernel(self.x, joint)
        y_ref = self.x @ codec.decode_additive_reference(joint).T
        np.testing.assert_allclose(y, y_ref, rtol=1e-4, atol=1e-5)

    def test_train_additive_joint_end_to_end(self):
        joint = codec.train_additive_joint(
            self.w, stages=2, sample_size=4096, iterations=5, joint_passes=2)
        greedy = self._greedy(2)
        self.assertLessEqual(_mse(self.w, joint), _mse(self.w, greedy))

    def test_validation(self):
        greedy = self._greedy(2)
        for bad_passes in (0, -1, 1.5, True):
            with self.assertRaises((ValueError, TypeError)):
                codec.refine_additive_joint(
                    self.w, greedy, passes=bad_passes)  # type: ignore[arg-type]
        other = codec.generate_matrix(64, 256, seed=7)
        with self.assertRaises(ValueError):
            codec.refine_additive_joint(other, greedy, passes=1)
        nan_w = self.w.copy()
        nan_w[0, 0] = np.nan
        with self.assertRaises(ValueError):
            codec.refine_additive_joint(nan_w, greedy, passes=1)


if __name__ == "__main__":
    unittest.main()


@unittest.skipIf(np is None, "numpy not installed")
class TrainCodebookUpdateTests(unittest.TestCase):
    def test_empty_clusters_reseeded_deterministically(self):
        # Poucos subvetores distintos, k maior: clusters vazios certos.
        w = np.zeros((16, 32), dtype=np.float32)
        w[::2] = 0.01
        a = codec.train_codebook(w, k=32, dim=4, sample_size=128,
                                 iterations=5)
        b = codec.train_codebook(w, k=32, dim=4, sample_size=128,
                                 iterations=5)
        self.assertTrue(np.array_equal(a, b))
        self.assertTrue(np.isfinite(a.astype(np.float32)).all())
        moments = np.ones(32)
        c = codec.train_codebook_weighted(
            w, moments, k=32, dim=4, sample_size=128, iterations=5)
        self.assertTrue(np.isfinite(c.astype(np.float32)).all())


@unittest.skipIf(np is None, "numpy not installed")
class Feature008BenchmarkSmokeTests(unittest.TestCase):
    def test_benchmark_smoke(self):
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run(
                [sys.executable, str(root / "benchmarks" / "feature008.py"),
                 "--size", "128", "--batch", "8", "--trials", "1",
                 "--out-dir", tmp],
                capture_output=True, text=True, timeout=300)
            self.assertEqual(out.returncode, 0, out.stderr)
            report = json.loads(
                (Path(tmp) / "feature008.json").read_text())
            self.assertEqual(
                set(report["variants"]),
                {"additive2_greedy", "additive2_joint",
                 "vq4_plain", "vq4_weighted"})
            self.assertIn("Synthetic", report["disclosure"])
            # Joint nunca pior em MSE; ponderado melhor no held-out
            # escalado, mesma taxa nos dois pares.
            v = report["variants"]
            self.assertLessEqual(v["additive2_joint"]["weight_mse"],
                                 v["additive2_greedy"]["weight_mse"])
            self.assertLess(
                v["vq4_weighted"]["error_held_out_scaled"]["relative_l2"],
                v["vq4_plain"]["error_held_out_scaled"]["relative_l2"])
