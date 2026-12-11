"""Feature 016: alternância triplo↔centros (triple-joint guardado).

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
class TripleJointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = codec.generate_matrix(128, 256, seed=7)
        cls.x = codec.generate_inputs(8, 256, seed=9)
        cls.codebooks = {
            stages: codec.train_additive_codebooks(
                cls.w, stages=stages, sample_size=4096, iterations=5)
            for stages in (1, 2, 3, 4)
        }

    def _best_pipeline(self, stages):
        # Melhor composição existente: beam-joint + par + triplo.
        beam = codec.encode_additive_beam(
            self.w, self.codebooks[stages], beam_width=8)
        joint = codec.refine_additive_beam_joint(
            self.w, beam, passes=2, beam_width=8)
        pair = codec.refine_additive_pairs(
            self.w, joint, passes=1, shortlist=16)
        return codec.refine_additive_triples(
            self.w, pair, passes=1, shortlist=8)

    def test_never_worse_than_input_and_same_rate(self):
        for stages in (3, 4):
            rep = self._best_pipeline(stages)
            refined = codec.refine_additive_triple_joint(
                self.w, rep, passes=2, shortlist=8)
            self.assertLessEqual(_mse(self.w, refined), _mse(self.w, rep))
            self.assertEqual(refined.codes.shape, rep.codes.shape)
            self.assertEqual(refined.codes.nbytes, rep.codes.nbytes)
            self.assertEqual(refined.codebooks.shape, rep.codebooks.shape)
            self.assertEqual(refined.codebooks.nbytes,
                             rep.codebooks.nbytes)
            self.assertEqual(refined.shape, rep.shape)
            self.assertEqual(refined.dim, rep.dim)

    def test_actually_improves_over_best_pipeline(self):
        # Reajustar centros para os códigos refinados fecha ganho que
        # beam-joint+par+triplo (centros congelados no triplo) não fecha.
        for stages in (3, 4):
            rep = self._best_pipeline(stages)
            refined = codec.refine_additive_triple_joint(self.w, rep)
            self.assertLess(_mse(self.w, refined), _mse(self.w, rep))

    def test_more_passes_never_worse(self):
        rep = self._best_pipeline(4)
        one = codec.refine_additive_triple_joint(self.w, rep, passes=1)
        three = codec.refine_additive_triple_joint(self.w, rep, passes=3)
        self.assertLessEqual(_mse(self.w, three), _mse(self.w, one))

    def test_weighted_never_worse_in_weighted_distortion(self):
        rng = np.random.default_rng(1)
        moments = np.exp(rng.standard_normal(256))
        beam = codec.encode_additive_beam(
            self.w, self.codebooks[4], beam_width=8, moments=moments)
        pair = codec.refine_additive_pairs(
            self.w, beam, passes=1, shortlist=16, moments=moments)
        refined = codec.refine_additive_triple_joint(
            self.w, pair, passes=2, shortlist=8, moments=moments)
        self.assertLessEqual(
            codec._additive_weighted_distortion(
                self.w, refined, moments),
            codec._additive_weighted_distortion(self.w, pair, moments))
        self.assertEqual(refined.codes.nbytes, pair.codes.nbytes)
        self.assertEqual(refined.codebooks.nbytes, pair.codebooks.nbytes)

    def test_fewer_than_three_stages_returns_input(self):
        for stages in (1, 2):
            rep = codec.encode_additive(self.w, self.codebooks[stages])
            self.assertIs(
                codec.refine_additive_triple_joint(self.w, rep), rep)

    def test_deterministic(self):
        rep = self._best_pipeline(4)
        a = codec.refine_additive_triple_joint(self.w, rep, passes=2)
        b = codec.refine_additive_triple_joint(self.w, rep, passes=2)
        self.assertTrue(np.array_equal(a.codes, b.codes))
        self.assertTrue(np.array_equal(a.codebooks, b.codebooks))

    def test_kernel_matches_decoded_reference(self):
        refined = codec.refine_additive_triple_joint(
            self.w, self._best_pipeline(4))
        y = codec.additive_lookup_kernel(self.x, refined)
        y_ref = self.x @ codec.decode_additive_reference(refined).T
        np.testing.assert_allclose(y, y_ref, rtol=1e-4, atol=1e-5)

    def test_validation(self):
        rep = self._best_pipeline(4)
        for bad_passes in (0, -1, 1.5, True):
            with self.assertRaises((ValueError, TypeError)):
                codec.refine_additive_triple_joint(
                    self.w, rep, passes=bad_passes)  # type: ignore[arg-type]
        for bad_shortlist in (0, -1, codec.MAX_CODEBOOK_K + 1, 1.5, True):
            with self.assertRaises((ValueError, TypeError)):
                codec.refine_additive_triple_joint(
                    self.w, rep,
                    shortlist=bad_shortlist)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            codec.refine_additive_triple_joint(
                self.w, self.codebooks[4])  # type: ignore[arg-type]
        other = codec.generate_matrix(64, 256, seed=7)
        with self.assertRaises(ValueError):
            codec.refine_additive_triple_joint(other, rep)
        with self.assertRaises(ValueError):
            codec.refine_additive_triple_joint(
                self.w, rep, moments=np.ones(128))


@unittest.skipIf(np is None, "numpy not installed")
class Feature016BenchmarkSmokeTests(unittest.TestCase):
    def test_benchmark_smoke(self):
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run(
                [sys.executable, str(root / "benchmarks" / "feature016.py"),
                 "--size", "128", "--batch", "8", "--trials", "1",
                 "--out-dir", tmp],
                capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stderr)
            report = json.loads(
                (Path(tmp) / "feature016.json").read_text())
            self.assertEqual(
                set(report["variants"]),
                {f"additive{s}_{v}" for s in (3, 4) for v in
                 ("beam_pair", "beam_joint_pair_triple8",
                  "beam_joint_pair_triple12",
                  "beam_joint_pair_triple_joint1",
                  "beam_joint_pair_triple_joint2")})
            self.assertIn("Synthetic", report["disclosure"])
            v = report["variants"]
            # Triple-joint nunca pior que a melhor composição
            # existente, mesma taxa.
            for stages in (3, 4):
                self.assertLessEqual(
                    v[f"additive{stages}_beam_joint_pair_triple_joint1"]
                    ["weight_mse"],
                    v[f"additive{stages}_beam_joint_pair_triple8"]
                    ["weight_mse"])
                self.assertEqual(
                    v[f"additive{stages}_beam_joint_pair_triple_joint1"]
                    ["artifact_bytes"],
                    v[f"additive{stages}_beam_joint_pair_triple8"]
                    ["artifact_bytes"])
