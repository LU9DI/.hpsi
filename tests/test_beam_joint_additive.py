"""Feature 012: beam-aware joint additive training.

Origem: follow-up aberto no converge da Feature 011 ("beam no treino
de codebooks"). Sintético apenas; nenhum fixture real (D-15 G0
bloqueado), nenhuma mudança de formato ou de taxa.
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
class BeamJointAdditiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = codec.generate_matrix(128, 256, seed=7)
        cls.x = codec.generate_inputs(8, 256, seed=9)
        cls.codebooks = {
            stages: codec.train_additive_codebooks(
                cls.w, stages=stages, sample_size=4096, iterations=5)
            for stages in (2, 4)
        }

    def test_never_worse_than_input_or_beam_and_same_rate(self):
        for stages in (2, 4):
            cb = self.codebooks[stages]
            greedy = codec.encode_additive(self.w, cb)
            beam = codec.encode_additive_beam(self.w, cb, beam_width=8)
            refined = codec.refine_additive_beam_joint(
                self.w, greedy, passes=2, beam_width=8)
            self.assertLessEqual(_mse(self.w, refined), _mse(self.w, greedy))
            self.assertLessEqual(_mse(self.w, refined), _mse(self.w, beam))
            self.assertEqual(refined.codes.shape, greedy.codes.shape)
            self.assertEqual(refined.codes.nbytes, greedy.codes.nbytes)
            self.assertEqual(refined.codebooks.nbytes, greedy.codebooks.nbytes)
            self.assertEqual(refined.shape, greedy.shape)
            self.assertEqual(refined.dim, greedy.dim)

    def test_actually_improves_over_beam_on_synthetic(self):
        # O laço beam <-> reajuste fecha ganho que nem o beam puro
        # (011) nem o joint guloso (008) fecham sozinhos.
        cb = self.codebooks[2]
        beam = codec.encode_additive_beam(self.w, cb, beam_width=8)
        refined = codec.refine_additive_beam_joint(
            self.w, beam, passes=2, beam_width=8)
        self.assertLess(_mse(self.w, refined), _mse(self.w, beam))

    def test_more_passes_never_worse(self):
        cb = self.codebooks[2]
        greedy = codec.encode_additive(self.w, cb)
        one = codec.refine_additive_beam_joint(
            self.w, greedy, passes=1, beam_width=8)
        three = codec.refine_additive_beam_joint(
            self.w, greedy, passes=3, beam_width=8)
        self.assertLessEqual(_mse(self.w, three), _mse(self.w, one))

    def test_weighted_never_worse_in_weighted_distortion(self):
        rng = np.random.default_rng(1)
        moments = np.exp(rng.standard_normal(256))
        cb = self.codebooks[2]
        beam = codec.encode_additive_beam(
            self.w, cb, beam_width=8, moments=moments)
        refined = codec.refine_additive_beam_joint(
            self.w, beam, passes=2, beam_width=8, moments=moments)
        self.assertLessEqual(
            codec._additive_weighted_distortion(self.w, refined, moments),
            codec._additive_weighted_distortion(self.w, beam, moments))
        self.assertEqual(refined.codes.nbytes, beam.codes.nbytes)
        self.assertEqual(refined.codebooks.nbytes, beam.codebooks.nbytes)

    def test_deterministic(self):
        cb = self.codebooks[2]
        greedy = codec.encode_additive(self.w, cb)
        a = codec.refine_additive_beam_joint(
            self.w, greedy, passes=2, beam_width=8)
        b = codec.refine_additive_beam_joint(
            self.w, greedy, passes=2, beam_width=8)
        self.assertTrue(np.array_equal(a.codes, b.codes))
        self.assertTrue(np.array_equal(a.codebooks, b.codebooks))

    def test_kernel_matches_decoded_reference(self):
        cb = self.codebooks[2]
        refined = codec.refine_additive_beam_joint(
            self.w, codec.encode_additive(self.w, cb),
            passes=2, beam_width=8)
        y = codec.additive_lookup_kernel(self.x, refined)
        y_ref = self.x @ codec.decode_additive_reference(refined).T
        np.testing.assert_allclose(y, y_ref, rtol=1e-4, atol=1e-5)

    def test_train_beam_joint_end_to_end(self):
        refined = codec.train_additive_beam_joint(
            self.w, stages=2, sample_size=4096, iterations=5,
            joint_passes=2, beam_width=8)
        beam = codec.encode_additive_beam(
            self.w, self.codebooks[2], beam_width=8)
        self.assertLessEqual(_mse(self.w, refined), _mse(self.w, beam))

    def test_train_beam_joint_weighted_end_to_end(self):
        rng = np.random.default_rng(1)
        moments = np.exp(rng.standard_normal(256))
        refined = codec.train_additive_beam_joint(
            self.w, stages=2, sample_size=4096, iterations=5,
            joint_passes=1, beam_width=4, moments=moments)
        cb = codec.train_additive_codebooks_weighted(
            self.w, moments, stages=2, sample_size=4096, iterations=5)
        beam = codec.encode_additive_beam(
            self.w, cb, beam_width=4, moments=moments)
        self.assertLessEqual(
            codec._additive_weighted_distortion(self.w, refined, moments),
            codec._additive_weighted_distortion(self.w, beam, moments))

    def test_validation(self):
        cb = self.codebooks[2]
        greedy = codec.encode_additive(self.w, cb)
        for bad_passes in (0, -1, 1.5, True):
            with self.assertRaises((ValueError, TypeError)):
                codec.refine_additive_beam_joint(
                    self.w, greedy, passes=bad_passes)  # type: ignore[arg-type]
        for bad_beam in (0, -1, codec.MAX_BEAM_WIDTH + 1, 1.5, True):
            with self.assertRaises((ValueError, TypeError)):
                codec.refine_additive_beam_joint(
                    self.w, greedy, beam_width=bad_beam)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            codec.refine_additive_beam_joint(
                self.w, greedy, refinement_passes=-1)
        with self.assertRaises(TypeError):
            codec.refine_additive_beam_joint(
                self.w, cb)  # type: ignore[arg-type]
        other = codec.generate_matrix(64, 256, seed=7)
        with self.assertRaises(ValueError):
            codec.refine_additive_beam_joint(other, greedy, passes=1)
        with self.assertRaises(ValueError):
            codec.refine_additive_beam_joint(
                self.w, greedy, moments=np.ones(128))
        with self.assertRaises(ValueError):
            codec.refine_additive_beam_joint(
                self.w, greedy, moments=-np.ones(256))
        nan_w = self.w.copy()
        nan_w[0, 0] = np.nan
        with self.assertRaises(ValueError):
            codec.refine_additive_beam_joint(nan_w, greedy, passes=1)


@unittest.skipIf(np is None, "numpy not installed")
class Feature012BenchmarkSmokeTests(unittest.TestCase):
    def test_benchmark_smoke(self):
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run(
                [sys.executable, str(root / "benchmarks" / "feature012.py"),
                 "--size", "128", "--batch", "8", "--trials", "1",
                 "--out-dir", tmp],
                capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stderr)
            report = json.loads(
                (Path(tmp) / "feature012.json").read_text())
            self.assertEqual(
                set(report["variants"]),
                {"additive2_greedy", "additive2_joint", "additive2_beam",
                 "additive2_joint_then_beam", "additive2_beam_joint",
                 "additive4_greedy", "additive4_beam",
                 "additive4_beam_joint"})
            self.assertIn("Synthetic", report["disclosure"])
            v = report["variants"]
            # Beam-joint nunca pior que beam puro, mesma taxa.
            for stages in (2, 4):
                self.assertLessEqual(
                    v[f"additive{stages}_beam_joint"]["weight_mse"],
                    v[f"additive{stages}_beam"]["weight_mse"])
                self.assertEqual(
                    v[f"additive{stages}_beam_joint"]["artifact_bytes"],
                    v[f"additive{stages}_beam"]["artifact_bytes"])


if __name__ == "__main__":
    unittest.main()
