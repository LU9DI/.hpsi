"""Feature 018: alternância par↔centros (pair-joint guardado, 1-2 estágios).

Sintético apenas; nenhum fixture real (D-15 G0 bloqueado), nenhuma
mudança de formato ou de taxa.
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
class PairJointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = codec.generate_matrix(128, 256, seed=7)
        cls.x = codec.generate_inputs(8, 256, seed=9)
        cls.codebooks = {
            stages: codec.train_additive_codebooks(
                cls.w, stages=stages, sample_size=4096, iterations=5)
            for stages in (1, 2)
        }

    def _best_pipeline(self, stages):
        # Melhor composição existente em 1-2 estágios: beam-joint + par.
        beam = codec.encode_additive_beam(
            self.w, self.codebooks[stages], beam_width=8)
        joint = codec.refine_additive_beam_joint(
            self.w, beam, passes=2, beam_width=8)
        if stages < 2:
            return joint
        return codec.refine_additive_pairs(
            self.w, joint, passes=1, shortlist=16)

    def test_never_worse_than_input_and_same_rate(self):
        for stages in (1, 2):
            rep = self._best_pipeline(stages)
            refined = codec.refine_additive_pair_joint(
                self.w, rep, passes=2, shortlist=16)
            self.assertLessEqual(_mse(self.w, refined), _mse(self.w, rep))
            self.assertEqual(refined.codes.shape, rep.codes.shape)
            self.assertEqual(refined.codes.nbytes, rep.codes.nbytes)
            self.assertEqual(refined.codebooks.shape, rep.codebooks.shape)
            self.assertEqual(refined.codebooks.nbytes,
                             rep.codebooks.nbytes)
            self.assertEqual(refined.shape, rep.shape)
            self.assertEqual(refined.dim, rep.dim)

    def test_actually_improves_over_best_pipeline(self):
        # Reajustar centros para os códigos do par fecha ganho que
        # beam-joint+par (centros congelados no par) não fecha; o
        # triple-joint (016) nem roda abaixo de 3 estágios.
        for stages in (1, 2):
            rep = self._best_pipeline(stages)
            refined = codec.refine_additive_pair_joint(self.w, rep)
            self.assertLess(_mse(self.w, refined), _mse(self.w, rep))

    def test_more_passes_never_worse(self):
        rep = self._best_pipeline(2)
        one = codec.refine_additive_pair_joint(self.w, rep, passes=1)
        three = codec.refine_additive_pair_joint(self.w, rep, passes=3)
        self.assertLessEqual(_mse(self.w, three), _mse(self.w, one))

    def test_weighted_never_worse_in_weighted_distortion(self):
        rng = np.random.default_rng(1)
        moments = np.exp(rng.standard_normal(256))
        for stages in (1, 2):
            beam = codec.encode_additive_beam(
                self.w, self.codebooks[stages], beam_width=8,
                moments=moments)
            rep = beam if stages < 2 else codec.refine_additive_pairs(
                self.w, beam, passes=1, shortlist=16, moments=moments)
            refined = codec.refine_additive_pair_joint(
                self.w, rep, passes=2, shortlist=16, moments=moments)
            self.assertLessEqual(
                codec._additive_weighted_distortion(
                    self.w, refined, moments),
                codec._additive_weighted_distortion(
                    self.w, rep, moments))
            self.assertEqual(refined.codes.nbytes, rep.codes.nbytes)
            self.assertEqual(refined.codebooks.nbytes,
                             rep.codebooks.nbytes)

    def test_deterministic(self):
        rep = self._best_pipeline(2)
        a = codec.refine_additive_pair_joint(self.w, rep, passes=2)
        b = codec.refine_additive_pair_joint(self.w, rep, passes=2)
        self.assertTrue(np.array_equal(a.codes, b.codes))
        self.assertTrue(np.array_equal(a.codebooks, b.codebooks))

    def test_kernel_matches_decoded_reference(self):
        refined = codec.refine_additive_pair_joint(
            self.w, self._best_pipeline(2))
        y = codec.additive_lookup_kernel(self.x, refined)
        y_ref = self.x @ codec.decode_additive_reference(refined).T
        np.testing.assert_allclose(y, y_ref, rtol=1e-4, atol=1e-5)

    def test_validation(self):
        rep = self._best_pipeline(2)
        for bad_passes in (0, -1, 1.5, True):
            with self.assertRaises((ValueError, TypeError)):
                codec.refine_additive_pair_joint(
                    self.w, rep, passes=bad_passes)  # type: ignore[arg-type]
        for bad_shortlist in (0, -1, codec.MAX_CODEBOOK_K + 1, 1.5, True):
            with self.assertRaises((ValueError, TypeError)):
                codec.refine_additive_pair_joint(
                    self.w, rep,
                    shortlist=bad_shortlist)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            codec.refine_additive_pair_joint(
                self.w, self.codebooks[2])  # type: ignore[arg-type]
        other = codec.generate_matrix(64, 256, seed=7)
        with self.assertRaises(ValueError):
            codec.refine_additive_pair_joint(other, rep)
        with self.assertRaises(ValueError):
            codec.refine_additive_pair_joint(
                self.w, rep, moments=np.ones(128))


@unittest.skipIf(np is None, "numpy not installed")
class Feature018BenchmarkSmokeTests(unittest.TestCase):
    def test_benchmark_smoke(self):
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run(
                [sys.executable, str(root / "benchmarks" / "feature018.py"),
                 "--size", "128", "--batch", "8", "--trials", "1",
                 "--out-dir", tmp],
                capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stderr)
            report = json.loads(
                (Path(tmp) / "feature018.json").read_text())
            self.assertEqual(
                set(report["variants"]),
                {f"additive{s}_{v}" for s in (1, 2) for v in
                 ("beam_pair", "beam_joint_pair", "beam_joint_pair_joint008",
                  "beam_joint_pair_pair_joint1",
                  "beam_joint_pair_pair_joint2")})
            self.assertIn("Synthetic", report["disclosure"])
            v = report["variants"]
            # Pair-joint nunca pior que a melhor composição
            # existente, mesma taxa.
            for stages in (1, 2):
                self.assertLessEqual(
                    v[f"additive{stages}_beam_joint_pair_pair_joint1"]
                    ["weight_mse"],
                    v[f"additive{stages}_beam_joint_pair"]["weight_mse"])
                self.assertEqual(
                    v[f"additive{stages}_beam_joint_pair_pair_joint1"]
                    ["artifact_bytes"],
                    v[f"additive{stages}_beam_joint_pair"]
                    ["artifact_bytes"])
