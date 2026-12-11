"""Feature 020: init k-means++ (019) composto com multi-restart (014).

Sintético apenas; nenhum fixture real (D-15 G0 bloqueado), nenhuma
mudança de formato ou de taxa. Default (init="forgy") é o
multi-restart histórico exato; a guarda compara contra o pipeline
de 1 restart com o mesmo init.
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


def _single(w, stages, init, moments=None):
    if moments is None:
        cb = codec.train_additive_codebooks(
            w, stages=stages, sample_size=4096, iterations=5, init=init)
    else:
        cb = codec.train_additive_codebooks_weighted(
            w, moments, stages=stages, sample_size=4096, iterations=5,
            init=init)
    rep = codec.encode_additive_beam(w, cb, beam_width=8, moments=moments)
    return codec.refine_additive_pairs(
        w, rep, passes=1, shortlist=16, moments=moments)


@unittest.skipIf(np is None, "numpy not installed")
class MultirestartKmeansppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = codec.generate_matrix(256, 256, seed=7)
        cls.kpp4 = codec.train_additive_multirestart(
            cls.w, stages=2, sample_size=4096, iterations=5, restarts=4,
            init="kmeans++")
        cls.single_kpp = _single(cls.w, 2, "kmeans++")

    def test_default_is_exactly_forgy(self):
        default = codec.train_additive_multirestart(
            self.w, stages=2, sample_size=4096, iterations=5, restarts=2)
        forgy = codec.train_additive_multirestart(
            self.w, stages=2, sample_size=4096, iterations=5, restarts=2,
            init="forgy")
        self.assertTrue(np.array_equal(default.codes, forgy.codes))
        self.assertTrue(np.array_equal(default.codebooks, forgy.codebooks))

    def test_restarts1_kmeanspp_is_single_pipeline(self):
        one = codec.train_additive_multirestart(
            self.w, stages=2, sample_size=4096, iterations=5, restarts=1,
            init="kmeans++")
        self.assertTrue(np.array_equal(one.codes, self.single_kpp.codes))
        self.assertTrue(
            np.array_equal(one.codebooks, self.single_kpp.codebooks))

    def test_guard_never_worse_than_same_init_single(self):
        self.assertLessEqual(_mse(self.w, self.kpp4),
                             _mse(self.w, self.single_kpp))
        self.assertEqual(self.kpp4.codes.nbytes,
                         self.single_kpp.codes.nbytes)
        self.assertEqual(self.kpp4.codebooks.nbytes,
                         self.single_kpp.codebooks.nbytes)

    def test_kmeanspp_deterministic_and_differs(self):
        again = codec.train_additive_multirestart(
            self.w, stages=2, sample_size=4096, iterations=5, restarts=4,
            init="kmeans++")
        self.assertTrue(np.array_equal(again.codes, self.kpp4.codes))
        self.assertTrue(
            np.array_equal(again.codebooks, self.kpp4.codebooks))
        forgy4 = codec.train_additive_multirestart(
            self.w, stages=2, sample_size=4096, iterations=5, restarts=4)
        self.assertFalse(
            np.array_equal(forgy4.codebooks, self.kpp4.codebooks))

    def test_weighted_kmeanspp_guard(self):
        rng = np.random.default_rng(1)
        moments = np.exp(rng.standard_normal(256))

        def weighted(rep):
            return float((moments * (
                codec.decode_additive_reference(rep) - self.w) ** 2
            ).mean())

        multi = codec.train_additive_multirestart(
            self.w, stages=2, sample_size=4096, iterations=5, restarts=2,
            moments=moments, init="kmeans++")
        single = _single(self.w, 2, "kmeans++", moments=moments)
        self.assertLessEqual(weighted(multi), weighted(single))
        self.assertTrue(np.isfinite(multi.codebooks.astype(np.float32)).all())

    def test_validation(self):
        for bad in ("kmeans", "", None, 1):
            with self.assertRaises(ValueError):
                codec.train_additive_multirestart(
                    self.w, stages=2, sample_size=1024, iterations=1,
                    restarts=2, init=bad)  # type: ignore[arg-type]


@unittest.skipIf(np is None, "numpy not installed")
class Feature020BenchmarkSmokeTests(unittest.TestCase):
    def test_benchmark_smoke(self):
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run(
                [sys.executable, str(root / "benchmarks" / "feature020.py"),
                 "--size", "128", "--batch", "8", "--trials", "1",
                 "--out-dir", tmp],
                capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stderr)
            report = json.loads(
                (Path(tmp) / "feature020.json").read_text())
            self.assertEqual(
                set(report["variants"]),
                {f"additive{s}_{v}" for s in (2, 4) for v in
                 ("multirestart4_forgy", "multirestart4_kmeanspp",
                  "multirestart2_kmeanspp")})
            self.assertIn("Synthetic", report["disclosure"])
            v = report["variants"]
            for stages in (2, 4):
                self.assertEqual(
                    v[f"additive{stages}_multirestart4_kmeanspp"]
                    ["artifact_bytes"],
                    v[f"additive{stages}_multirestart4_forgy"]
                    ["artifact_bytes"])
