"""Feature 013: refinamento aditivo por pares (2-opt com shortlist).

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
class PairRefinementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = codec.generate_matrix(128, 256, seed=7)
        cls.x = codec.generate_inputs(8, 256, seed=9)
        cls.codebooks = {
            stages: codec.train_additive_codebooks(
                cls.w, stages=stages, sample_size=4096, iterations=5)
            for stages in (1, 2, 4)
        }

    def test_never_worse_than_input_and_same_rate(self):
        for stages in (2, 4):
            cb = self.codebooks[stages]
            for rep in (codec.encode_additive(self.w, cb),
                        codec.encode_additive_beam(
                            self.w, cb, beam_width=8)):
                refined = codec.refine_additive_pairs(
                    self.w, rep, passes=2, shortlist=16)
                self.assertLessEqual(_mse(self.w, refined),
                                     _mse(self.w, rep))
                self.assertEqual(refined.codes.shape, rep.codes.shape)
                self.assertEqual(refined.codes.nbytes, rep.codes.nbytes)
                self.assertEqual(refined.codebooks.nbytes,
                                 rep.codebooks.nbytes)
                self.assertTrue(np.array_equal(refined.codebooks,
                                               rep.codebooks))
                self.assertEqual(refined.shape, rep.shape)
                self.assertEqual(refined.dim, rep.dim)

    def test_actually_improves_over_beam_and_beam_joint(self):
        # O 2-opt fecha ganho que troca isolada (003), beam (011) e
        # reajuste de centros (012) não fecham sozinhos.
        cb = self.codebooks[4]
        beam = codec.encode_additive_beam(self.w, cb, beam_width=8)
        refined = codec.refine_additive_pairs(
            self.w, beam, passes=1, shortlist=16)
        self.assertLess(_mse(self.w, refined), _mse(self.w, beam))
        beam_joint = codec.refine_additive_beam_joint(
            self.w, codec.encode_additive(self.w, cb),
            passes=2, beam_width=8)
        refined_bj = codec.refine_additive_pairs(
            self.w, beam_joint, passes=1, shortlist=16)
        self.assertLessEqual(_mse(self.w, refined_bj),
                             _mse(self.w, beam_joint))

    def test_more_passes_and_shortlist_never_worse(self):
        cb = self.codebooks[4]
        beam = codec.encode_additive_beam(self.w, cb, beam_width=8)
        one = codec.refine_additive_pairs(
            self.w, beam, passes=1, shortlist=16)
        three = codec.refine_additive_pairs(
            self.w, beam, passes=3, shortlist=16)
        self.assertLessEqual(_mse(self.w, three), _mse(self.w, one))
        small = codec.refine_additive_pairs(
            self.w, beam, passes=1, shortlist=4)
        large = codec.refine_additive_pairs(
            self.w, beam, passes=1, shortlist=32)
        self.assertLessEqual(_mse(self.w, large),
                             _mse(self.w, small) * (1 + 1e-9))

    def test_weighted_never_worse_in_weighted_distortion(self):
        rng = np.random.default_rng(1)
        moments = np.exp(rng.standard_normal(256))
        cb = self.codebooks[2]
        beam = codec.encode_additive_beam(
            self.w, cb, beam_width=8, moments=moments)
        refined = codec.refine_additive_pairs(
            self.w, beam, passes=2, shortlist=16, moments=moments)
        self.assertLessEqual(
            codec._additive_weighted_distortion(self.w, refined, moments),
            codec._additive_weighted_distortion(self.w, beam, moments))
        self.assertEqual(refined.codes.nbytes, beam.codes.nbytes)
        self.assertTrue(np.array_equal(refined.codebooks, beam.codebooks))

    def test_single_stage_returns_input(self):
        rep = codec.encode_additive(self.w, self.codebooks[1])
        self.assertIs(codec.refine_additive_pairs(self.w, rep), rep)

    def test_deterministic(self):
        cb = self.codebooks[2]
        beam = codec.encode_additive_beam(self.w, cb, beam_width=8)
        a = codec.refine_additive_pairs(self.w, beam, passes=2)
        b = codec.refine_additive_pairs(self.w, beam, passes=2)
        self.assertTrue(np.array_equal(a.codes, b.codes))
        self.assertTrue(np.array_equal(a.codebooks, b.codebooks))

    def test_kernel_matches_decoded_reference(self):
        cb = self.codebooks[2]
        refined = codec.refine_additive_pairs(
            self.w, codec.encode_additive_beam(self.w, cb, beam_width=8))
        y = codec.additive_lookup_kernel(self.x, refined)
        y_ref = self.x @ codec.decode_additive_reference(refined).T
        np.testing.assert_allclose(y, y_ref, rtol=1e-4, atol=1e-5)

    def test_validation(self):
        cb = self.codebooks[2]
        beam = codec.encode_additive_beam(self.w, cb, beam_width=8)
        for bad_passes in (0, -1, 1.5, True):
            with self.assertRaises((ValueError, TypeError)):
                codec.refine_additive_pairs(
                    self.w, beam, passes=bad_passes)  # type: ignore[arg-type]
        for bad_shortlist in (0, -1, codec.MAX_CODEBOOK_K + 1, 1.5, True):
            with self.assertRaises((ValueError, TypeError)):
                codec.refine_additive_pairs(
                    self.w, beam,
                    shortlist=bad_shortlist)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            codec.refine_additive_pairs(
                self.w, cb)  # type: ignore[arg-type]
        other = codec.generate_matrix(64, 256, seed=7)
        with self.assertRaises(ValueError):
            codec.refine_additive_pairs(other, beam)
        with self.assertRaises(ValueError):
            codec.refine_additive_pairs(
                self.w, beam, moments=np.ones(128))
        with self.assertRaises(ValueError):
            codec.refine_additive_pairs(
                self.w, beam, moments=-np.ones(256))
        nan_w = self.w.copy()
        nan_w[0, 0] = np.nan
        with self.assertRaises(ValueError):
            codec.refine_additive_pairs(nan_w, beam)


@unittest.skipIf(np is None, "numpy not installed")
class Feature013BenchmarkSmokeTests(unittest.TestCase):
    def test_benchmark_smoke(self):
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run(
                [sys.executable, str(root / "benchmarks" / "feature013.py"),
                 "--size", "128", "--batch", "8", "--trials", "1",
                 "--out-dir", tmp],
                capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stderr)
            report = json.loads(
                (Path(tmp) / "feature013.json").read_text())
            self.assertEqual(
                set(report["variants"]),
                {"additive2_beam", "additive2_beam_pair",
                 "additive2_beam_joint", "additive2_beam_joint_pair",
                 "additive4_beam", "additive4_beam_pair",
                 "additive4_beam_joint", "additive4_beam_joint_pair"})
            self.assertIn("Synthetic", report["disclosure"])
            v = report["variants"]
            # Par nunca pior que a entrada, mesma taxa.
            for stages in (2, 4):
                for base in ("beam", "beam_joint"):
                    self.assertLessEqual(
                        v[f"additive{stages}_{base}_pair"]["weight_mse"],
                        v[f"additive{stages}_{base}"]["weight_mse"])
                    self.assertEqual(
                        v[f"additive{stages}_{base}_pair"]["artifact_bytes"],
                        v[f"additive{stages}_{base}"]["artifact_bytes"])


if __name__ == "__main__":
    unittest.main()
