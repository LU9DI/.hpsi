"""Feature 021: init misto por restart no multi-restart (014/020).

Sintético apenas; nenhum fixture real (D-15 G0 bloqueado), nenhuma
mudança de formato ou de taxa. Restart par Forgy, ímpar k-means++;
a guarda compara contra o pipeline de 1 restart Forgy, sem guarda
prometida contra o puro k-means++.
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


def _single_forgy(w, stages, moments=None):
    if moments is None:
        cb = codec.train_additive_codebooks(
            w, stages=stages, sample_size=4096, iterations=5)
    else:
        cb = codec.train_additive_codebooks_weighted(
            w, moments, stages=stages, sample_size=4096, iterations=5)
    rep = codec.encode_additive_beam(w, cb, beam_width=8, moments=moments)
    return codec.refine_additive_pairs(
        w, rep, passes=1, shortlist=16, moments=moments)


@unittest.skipIf(np is None, "numpy not installed")
class MixedInitMultirestartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = codec.generate_matrix(256, 256, seed=7)
        cls.mixed4 = codec.train_additive_multirestart(
            cls.w, stages=2, sample_size=4096, iterations=5, restarts=4,
            init="mixed")
        cls.single_forgy = _single_forgy(cls.w, 2)

    def test_restarts1_mixed_is_forgy_single_pipeline(self):
        one = codec.train_additive_multirestart(
            self.w, stages=2, sample_size=4096, iterations=5, restarts=1,
            init="mixed")
        self.assertTrue(np.array_equal(one.codes, self.single_forgy.codes))
        self.assertTrue(
            np.array_equal(one.codebooks, self.single_forgy.codebooks))

    def test_guard_never_worse_than_forgy_single(self):
        self.assertLessEqual(_mse(self.w, self.mixed4),
                             _mse(self.w, self.single_forgy))
        self.assertEqual(self.mixed4.codes.nbytes,
                         self.single_forgy.codes.nbytes)
        self.assertEqual(self.mixed4.codebooks.nbytes,
                         self.single_forgy.codebooks.nbytes)

    def test_mixed_deterministic(self):
        again = codec.train_additive_multirestart(
            self.w, stages=2, sample_size=4096, iterations=5, restarts=4,
            init="mixed")
        self.assertTrue(np.array_equal(again.codes, self.mixed4.codes))
        self.assertTrue(
            np.array_equal(again.codebooks, self.mixed4.codebooks))

    def test_weighted_mixed_guard(self):
        rng = np.random.default_rng(1)
        moments = np.exp(rng.standard_normal(256))

        def weighted(rep):
            return float((moments * (
                codec.decode_additive_reference(rep) - self.w) ** 2
            ).mean())

        multi = codec.train_additive_multirestart(
            self.w, stages=2, sample_size=4096, iterations=5, restarts=4,
            moments=moments, init="mixed")
        single = _single_forgy(self.w, 2, moments=moments)
        self.assertLessEqual(weighted(multi), weighted(single))
        self.assertTrue(np.isfinite(multi.codebooks.astype(np.float32)).all())

    def test_validation(self):
        for bad in ("kmeans", "", None, 1):
            with self.assertRaises(ValueError):
                codec.train_additive_multirestart(
                    self.w, stages=2, sample_size=1024, iterations=1,
                    restarts=2, init=bad)  # type: ignore[arg-type]
        # "mixed" is a policy between restarts, not a center init:
        # the single-codebook trainers keep rejecting it.
        with self.assertRaises(ValueError):
            codec.train_additive_codebooks(
                self.w, stages=2, sample_size=1024, iterations=1,
                init="mixed")


@unittest.skipIf(np is None, "numpy not installed")
class Feature021BenchmarkSmokeTests(unittest.TestCase):
    def test_benchmark_smoke(self):
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run(
                [sys.executable, str(root / "benchmarks" / "feature021.py"),
                 "--size", "128", "--batch", "8", "--trials", "1",
                 "--out-dir", tmp],
                capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stderr)
            report = json.loads(
                (Path(tmp) / "feature021.json").read_text())
            self.assertEqual(
                set(report["variants"]),
                {f"additive{s}_{v}" for s in (2, 4) for v in
                 ("multirestart4_forgy", "multirestart4_kmeanspp",
                  "multirestart4_mixed", "multirestart2_mixed")})
            self.assertIn("Synthetic", report["disclosure"])
            v = report["variants"]
            for stages in (2, 4):
                self.assertEqual(
                    v[f"additive{stages}_multirestart4_mixed"]
                    ["artifact_bytes"],
                    v[f"additive{stages}_multirestart4_forgy"]
                    ["artifact_bytes"])
