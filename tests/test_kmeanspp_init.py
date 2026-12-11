"""Feature 019: inicialização k-means++ no treino de codebooks.

Sintético apenas; nenhum fixture real (D-15 G0 bloqueado), nenhuma
mudança de formato ou de taxa. Default (init="forgy") é o treino
histórico exato; k-means++ pode perder (FR-002) e isso é medido.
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
class KmeansppInitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = codec.generate_matrix(128, 256, seed=7)

    def test_default_is_exactly_forgy(self):
        for stages in (2, 4):
            default = codec.train_additive_codebooks(
                self.w, stages=stages, sample_size=4096, iterations=5)
            forgy = codec.train_additive_codebooks(
                self.w, stages=stages, sample_size=4096, iterations=5,
                init="forgy")
            self.assertTrue(np.array_equal(default, forgy))

    def test_kmeanspp_deterministic_and_differs(self):
        a = codec.train_additive_codebooks(
            self.w, stages=4, sample_size=4096, iterations=5,
            init="kmeans++")
        b = codec.train_additive_codebooks(
            self.w, stages=4, sample_size=4096, iterations=5,
            init="kmeans++")
        forgy = codec.train_additive_codebooks(
            self.w, stages=4, sample_size=4096, iterations=5)
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, forgy))
        self.assertEqual(a.shape, forgy.shape)
        self.assertEqual(a.nbytes, forgy.nbytes)
        self.assertTrue(np.isfinite(a.astype(np.float32)).all())

    def test_kmeanspp_improves_on_fixture(self):
        # Medido no protótipo/benchmark sintético 512x512; não é
        # invariante geral (FR-002: em 256x256/2 estágios perdeu).
        w = codec.generate_matrix(256, 256, seed=7)
        reps = {}
        for init in ("forgy", "kmeans++"):
            codebooks = codec.train_additive_codebooks(
                w, stages=4, sample_size=8192, iterations=10, init=init)
            beam = codec.encode_additive_beam(w, codebooks, beam_width=8)
            reps[init] = codec.refine_additive_pairs(
                w, beam, passes=1, shortlist=16)
        self.assertLess(_mse(w, reps["kmeans++"]), _mse(w, reps["forgy"]))
        self.assertEqual(reps["kmeans++"].codes.nbytes,
                         reps["forgy"].codes.nbytes)
        self.assertEqual(reps["kmeans++"].codebooks.nbytes,
                         reps["forgy"].codebooks.nbytes)

    def test_weighted_kmeanspp_deterministic(self):
        rng = np.random.default_rng(1)
        moments = np.exp(rng.standard_normal(256))
        a = codec.train_additive_codebooks_weighted(
            self.w, moments, stages=2, sample_size=4096, iterations=5,
            init="kmeans++")
        b = codec.train_additive_codebooks_weighted(
            self.w, moments, stages=2, sample_size=4096, iterations=5,
            init="kmeans++")
        self.assertTrue(np.array_equal(a, b))
        self.assertTrue(np.isfinite(a.astype(np.float32)).all())

    def test_degenerate_sample(self):
        w = np.zeros((64, 64), dtype=np.float32)
        cb = codec.train_codebook(
            w, k=16, dim=8, sample_size=256, iterations=3,
            init="kmeans++")
        self.assertTrue(np.isfinite(cb.astype(np.float32)).all())

    def test_validation(self):
        for bad in ("kmeans", "", None, 1):
            with self.assertRaises(ValueError):
                codec.train_codebook(
                    self.w, sample_size=1024, iterations=1,
                    init=bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                codec.train_additive_codebooks(
                    self.w, stages=2, sample_size=1024, iterations=1,
                    init=bad)  # type: ignore[arg-type]
        for init in ("forgy", "kmeans++"):
            with self.assertRaises(ValueError):
                codec.train_codebook(
                    self.w, k=256, sample_size=128, iterations=1,
                    init=init)


@unittest.skipIf(np is None, "numpy not installed")
class Feature019BenchmarkSmokeTests(unittest.TestCase):
    def test_benchmark_smoke(self):
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run(
                [sys.executable, str(root / "benchmarks" / "feature019.py"),
                 "--size", "128", "--batch", "8", "--trials", "1",
                 "--out-dir", tmp],
                capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stderr)
            report = json.loads(
                (Path(tmp) / "feature019.json").read_text())
            self.assertEqual(
                set(report["variants"]),
                {f"additive{s}_{v}" for s in (2, 4) for v in
                 ("beam_pair_forgy", "beam_pair_kmeanspp",
                  "beam_pair_kmeanspp_half")})
            self.assertIn("Synthetic", report["disclosure"])
            v = report["variants"]
            for stages in (2, 4):
                self.assertEqual(
                    v[f"additive{stages}_beam_pair_kmeanspp"]
                    ["artifact_bytes"],
                    v[f"additive{stages}_beam_pair_forgy"]
                    ["artifact_bytes"])
