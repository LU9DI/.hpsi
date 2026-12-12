"""Feature 022: beam-joint no pipeline final do multi-restart.

Sintético apenas; nenhum fixture real (D-15 G0 bloqueado), nenhuma
mudança de formato ou de taxa. `joint_passes=0` reproduz a 021;
com joint, baseline e finalista usam o mesmo pipeline e a guarda
compara contra 1 restart com a mesma configuração.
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


def _single(w, stages, joint_passes=0, moments=None):
    if moments is None:
        cb = codec.train_additive_codebooks(
            w, stages=stages, sample_size=4096, iterations=5)
    else:
        cb = codec.train_additive_codebooks_weighted(
            w, moments, stages=stages, sample_size=4096, iterations=5)
    rep = codec.encode_additive_beam(w, cb, beam_width=8, moments=moments)
    if joint_passes >= 1:
        rep = codec.refine_additive_beam_joint(
            w, rep, passes=joint_passes, beam_width=8, moments=moments)
    return codec.refine_additive_pairs(
        w, rep, passes=1, shortlist=16, moments=moments)


@unittest.skipIf(np is None, "numpy not installed")
class BeamJointMultirestartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = codec.generate_matrix(256, 256, seed=7)
        cls.mixed_joint = codec.train_additive_multirestart(
            cls.w, stages=2, sample_size=4096, iterations=5, restarts=4,
            init="mixed", joint_passes=1)
        cls.single_joint = _single(cls.w, 2, joint_passes=1)

    def test_default_joint0_is_feature021_pipeline(self):
        one = codec.train_additive_multirestart(
            self.w, stages=2, sample_size=4096, iterations=5, restarts=1,
            init="mixed")
        plain = _single(self.w, 2)
        self.assertTrue(np.array_equal(one.codes, plain.codes))
        self.assertTrue(np.array_equal(one.codebooks, plain.codebooks))

    def test_restarts1_joint_is_single_joint_pipeline(self):
        one = codec.train_additive_multirestart(
            self.w, stages=2, sample_size=4096, iterations=5, restarts=1,
            init="mixed", joint_passes=1)
        self.assertTrue(np.array_equal(one.codes, self.single_joint.codes))
        self.assertTrue(
            np.array_equal(one.codebooks, self.single_joint.codebooks))

    def test_guard_never_worse_than_single_joint(self):
        self.assertLessEqual(_mse(self.w, self.mixed_joint),
                             _mse(self.w, self.single_joint))
        self.assertEqual(self.mixed_joint.codes.nbytes,
                         self.single_joint.codes.nbytes)
        self.assertEqual(self.mixed_joint.codebooks.nbytes,
                         self.single_joint.codebooks.nbytes)

    def test_joint_deterministic(self):
        again = codec.train_additive_multirestart(
            self.w, stages=2, sample_size=4096, iterations=5, restarts=4,
            init="mixed", joint_passes=1)
        self.assertTrue(np.array_equal(again.codes, self.mixed_joint.codes))
        self.assertTrue(
            np.array_equal(again.codebooks, self.mixed_joint.codebooks))

    def test_weighted_joint_guard(self):
        rng = np.random.default_rng(1)
        moments = np.exp(rng.standard_normal(256))

        def weighted(rep):
            return float((moments * (
                codec.decode_additive_reference(rep) - self.w) ** 2
            ).mean())

        multi = codec.train_additive_multirestart(
            self.w, stages=2, sample_size=4096, iterations=5, restarts=4,
            moments=moments, init="mixed", joint_passes=1)
        single = _single(self.w, 2, joint_passes=1, moments=moments)
        self.assertLessEqual(weighted(multi), weighted(single))
        self.assertTrue(np.isfinite(multi.codebooks.astype(np.float32)).all())

    def test_validation(self):
        with self.assertRaises(ValueError):
            codec.train_additive_multirestart(
                self.w, stages=2, sample_size=1024, iterations=1,
                restarts=2, joint_passes=-1)
        with self.assertRaises((TypeError, ValueError)):
            codec.train_additive_multirestart(
                self.w, stages=2, sample_size=1024, iterations=1,
                restarts=2, joint_passes=1.5)  # type: ignore[arg-type]


@unittest.skipIf(np is None, "numpy not installed")
class Feature022BenchmarkSmokeTests(unittest.TestCase):
    def test_benchmark_smoke(self):
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run(
                [sys.executable, str(root / "benchmarks" / "feature022.py"),
                 "--size", "128", "--batch", "8", "--trials", "1",
                 "--out-dir", tmp],
                capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stderr)
            report = json.loads(
                (Path(tmp) / "feature022.json").read_text())
            self.assertEqual(
                set(report["variants"]),
                {f"additive{s}_{v}" for s in (2, 4) for v in
                 ("multirestart4_mixed_joint0",
                  "multirestart4_mixed_joint1",
                  "multirestart4_forgy_joint1")})
            self.assertIn("Synthetic", report["disclosure"])
            v = report["variants"]
            for stages in (2, 4):
                self.assertEqual(
                    v[f"additive{stages}_multirestart4_mixed_joint1"]
                    ["artifact_bytes"],
                    v[f"additive{stages}_multirestart4_mixed_joint0"]
                    ["artifact_bytes"])
