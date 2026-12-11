"""Feature 014: multi-restart de treino aditivo com finalista guardado.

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


def _baseline(w, stages, moments=None, pair_passes=1):
    if moments is None:
        cb = codec.train_additive_codebooks(
            w, stages=stages, sample_size=4096, iterations=5)
    else:
        cb = codec.train_additive_codebooks_weighted(
            w, moments, stages=stages, sample_size=4096, iterations=5)
    rep = codec.encode_additive_beam(
        w, cb, beam_width=8, moments=moments)
    if pair_passes >= 1:
        rep = codec.refine_additive_pairs(
            w, rep, passes=pair_passes, shortlist=16, moments=moments)
    return rep


@unittest.skipIf(np is None, "numpy not installed")
class MultirestartTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = codec.generate_matrix(256, 256, seed=7)
        cls.x = codec.generate_inputs(8, 256, seed=9)
        cls.baseline2 = _baseline(cls.w, 2)
        cls.multi2 = codec.train_additive_multirestart(
            cls.w, stages=2, sample_size=4096, iterations=5, restarts=4)
        cls.small = codec.generate_matrix(128, 256, seed=7)

    def test_never_worse_than_baseline_and_same_rate(self):
        self.assertLessEqual(_mse(self.w, self.multi2),
                             _mse(self.w, self.baseline2))
        self.assertEqual(self.multi2.codes.shape, self.baseline2.codes.shape)
        self.assertEqual(self.multi2.codes.nbytes,
                         self.baseline2.codes.nbytes)
        self.assertEqual(self.multi2.codebooks.shape,
                         self.baseline2.codebooks.shape)
        self.assertEqual(self.multi2.codebooks.nbytes,
                         self.baseline2.codebooks.nbytes)
        self.assertEqual(self.multi2.shape, self.baseline2.shape)
        self.assertEqual(self.multi2.dim, self.baseline2.dim)
        # 4 estágios em matriz menor: guarda vale mesmo sem ganho.
        baseline4 = _baseline(self.small, 4)
        multi4 = codec.train_additive_multirestart(
            self.small, stages=4, sample_size=4096, iterations=5,
            restarts=4)
        self.assertLessEqual(_mse(self.small, multi4),
                             _mse(self.small, baseline4))
        self.assertEqual(multi4.codes.nbytes, baseline4.codes.nbytes)

    def test_actually_improves_when_a_restart_wins(self):
        # Neste caso sintético um restart não-baseline vence o
        # pipeline de um restart só na mesma taxa.
        self.assertLess(_mse(self.w, self.multi2),
                        _mse(self.w, self.baseline2))

    def test_single_restart_is_exactly_the_baseline_pipeline(self):
        one = codec.train_additive_multirestart(
            self.w, stages=2, sample_size=4096, iterations=5, restarts=1)
        self.assertTrue(np.array_equal(one.codes, self.baseline2.codes))
        self.assertTrue(np.array_equal(one.codebooks,
                                       self.baseline2.codebooks))

    def test_pair_passes_zero_skips_pair_and_stays_guarded(self):
        baseline = _baseline(self.small, 2, pair_passes=0)
        multi = codec.train_additive_multirestart(
            self.small, stages=2, sample_size=4096, iterations=5,
            restarts=4, pair_passes=0)
        self.assertLessEqual(_mse(self.small, multi),
                             _mse(self.small, baseline))

    def test_weighted_never_worse_in_weighted_distortion(self):
        rng = np.random.default_rng(1)
        moments = np.exp(rng.standard_normal(256))
        baseline = _baseline(self.small, 2, moments=moments)
        multi = codec.train_additive_multirestart(
            self.small, stages=2, sample_size=4096, iterations=5,
            restarts=4, moments=moments)
        self.assertLessEqual(
            codec._additive_weighted_distortion(self.small, multi, moments),
            codec._additive_weighted_distortion(
                self.small, baseline, moments))
        self.assertEqual(multi.codes.nbytes, baseline.codes.nbytes)

    def test_deterministic(self):
        a = codec.train_additive_multirestart(
            self.small, stages=2, sample_size=4096, iterations=5,
            restarts=3)
        b = codec.train_additive_multirestart(
            self.small, stages=2, sample_size=4096, iterations=5,
            restarts=3)
        self.assertTrue(np.array_equal(a.codes, b.codes))
        self.assertTrue(np.array_equal(a.codebooks, b.codebooks))

    def test_kernel_matches_decoded_reference(self):
        y = codec.additive_lookup_kernel(self.x, self.multi2)
        y_ref = self.x @ codec.decode_additive_reference(self.multi2).T
        np.testing.assert_allclose(y, y_ref, rtol=1e-4, atol=1e-5)

    def test_validation(self):
        for kwargs in (
                {"restarts": 0}, {"restarts": -1},
                {"restarts": codec.MAX_RESTARTS + 1},
                {"restarts": 1.5}, {"restarts": True},
                {"stages": 0}, {"dim": 0}, {"dim": 7},
                {"k": 0}, {"k": codec.MAX_CODEBOOK_K + 1},
                {"sample_size": 0}, {"iterations": -1},
                {"beam_width": 0},
                {"beam_width": codec.MAX_BEAM_WIDTH + 1},
                {"pair_passes": -1}, {"pair_shortlist": 0},
                {"pair_shortlist": codec.MAX_CODEBOOK_K + 1},
                {"moments": np.ones(128)},
                {"moments": -np.ones(256)}):
            kwargs.setdefault("stages", 2)
            with self.assertRaises((ValueError, TypeError), msg=str(kwargs)):
                codec.train_additive_multirestart(
                    self.small, sample_size=4096, iterations=5, **kwargs)
        nan_w = self.small.copy()
        nan_w[0, 0] = np.nan
        with self.assertRaises(ValueError):
            codec.train_additive_multirestart(nan_w, stages=2)


@unittest.skipIf(np is None, "numpy not installed")
class Feature014BenchmarkSmokeTests(unittest.TestCase):
    def test_benchmark_smoke(self):
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run(
                [sys.executable, str(root / "benchmarks" / "feature014.py"),
                 "--size", "128", "--batch", "8", "--trials", "1",
                 "--out-dir", tmp],
                capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stderr)
            report = json.loads(
                (Path(tmp) / "feature014.json").read_text())
            self.assertEqual(
                set(report["variants"]),
                {"additive2_beam_pair", "additive2_multirestart4",
                 "additive4_beam_pair", "additive4_multirestart4"})
            self.assertIn("Synthetic", report["disclosure"])
            v = report["variants"]
            # Multi-restart nunca pior que o baseline, mesma taxa.
            for stages in (2, 4):
                self.assertLessEqual(
                    v[f"additive{stages}_multirestart4"]["weight_mse"],
                    v[f"additive{stages}_beam_pair"]["weight_mse"])
                self.assertEqual(
                    v[f"additive{stages}_multirestart4"]["artifact_bytes"],
                    v[f"additive{stages}_beam_pair"]["artifact_bytes"])


if __name__ == "__main__":
    unittest.main()
