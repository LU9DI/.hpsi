"""Feature 025: triple-joint no pipeline final do multi-restart.

Sintético apenas; nenhum fixture real (D-15 G0 bloqueado), nenhuma
mudança de formato ou de taxa. `triple_joint_passes=0` reproduz a
022; com triple-joint (último passo, guardado), baseline e finalista
usam o mesmo pipeline, a guarda compara contra 1 restart com a
mesma configuração e o resultado nunca é pior que o mesmo
multi-restart sem triple-joint. Abaixo de 3 estágios é no-op.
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


def _single(w, stages, triple_joint_passes=0, moments=None):
    if moments is None:
        cb = codec.train_additive_codebooks(
            w, stages=stages, sample_size=4096, iterations=5)
    else:
        cb = codec.train_additive_codebooks_weighted(
            w, moments, stages=stages, sample_size=4096, iterations=5)
    rep = codec.encode_additive_beam(w, cb, beam_width=8, moments=moments)
    rep = codec.refine_additive_beam_joint(
        w, rep, passes=1, beam_width=8, moments=moments)
    rep = codec.refine_additive_pairs(
        w, rep, passes=1, shortlist=16, moments=moments)
    if triple_joint_passes >= 1:
        rep = codec.refine_additive_triple_joint(
            w, rep, passes=triple_joint_passes, shortlist=8,
            moments=moments)
    return rep


@unittest.skipIf(np is None, "numpy not installed")
class TripleJointMultirestartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = codec.generate_matrix(256, 256, seed=7)
        cls.mixed_triple = codec.train_additive_multirestart(
            cls.w, stages=3, sample_size=4096, iterations=5, restarts=4,
            init="mixed", joint_passes=1, triple_joint_passes=1)
        cls.mixed_no_triple = codec.train_additive_multirestart(
            cls.w, stages=3, sample_size=4096, iterations=5, restarts=4,
            init="mixed", joint_passes=1)
        cls.single_triple = _single(cls.w, 3, triple_joint_passes=1)

    def test_default_triple0_is_feature022_pipeline(self):
        one = codec.train_additive_multirestart(
            self.w, stages=3, sample_size=4096, iterations=5, restarts=1,
            init="mixed", joint_passes=1)
        plain = _single(self.w, 3)
        self.assertTrue(np.array_equal(one.codes, plain.codes))
        self.assertTrue(np.array_equal(one.codebooks, plain.codebooks))

    def test_restarts1_triple_is_single_triple_pipeline(self):
        one = codec.train_additive_multirestart(
            self.w, stages=3, sample_size=4096, iterations=5, restarts=1,
            init="mixed", joint_passes=1, triple_joint_passes=1)
        self.assertTrue(np.array_equal(one.codes, self.single_triple.codes))
        self.assertTrue(
            np.array_equal(one.codebooks, self.single_triple.codebooks))

    def test_guards_never_worse(self):
        # vs 1 restart, mesma configuração (guarda 014/022).
        self.assertLessEqual(_mse(self.w, self.mixed_triple),
                             _mse(self.w, self.single_triple))
        # vs mesmo multi-restart sem triple-joint: triple-joint é o
        # último passo e é guardado, logo a promessa é estrita.
        self.assertLessEqual(_mse(self.w, self.mixed_triple),
                             _mse(self.w, self.mixed_no_triple))
        self.assertEqual(self.mixed_triple.codes.nbytes,
                         self.mixed_no_triple.codes.nbytes)
        self.assertEqual(self.mixed_triple.codebooks.nbytes,
                         self.mixed_no_triple.codebooks.nbytes)

    def test_below_three_stages_is_noop(self):
        with_triple = codec.train_additive_multirestart(
            self.w, stages=2, sample_size=4096, iterations=5, restarts=2,
            init="mixed", joint_passes=1, triple_joint_passes=1)
        without = codec.train_additive_multirestart(
            self.w, stages=2, sample_size=4096, iterations=5, restarts=2,
            init="mixed", joint_passes=1)
        self.assertTrue(np.array_equal(with_triple.codes, without.codes))
        self.assertTrue(
            np.array_equal(with_triple.codebooks, without.codebooks))

    def test_triple_deterministic(self):
        again = codec.train_additive_multirestart(
            self.w, stages=3, sample_size=4096, iterations=5, restarts=4,
            init="mixed", joint_passes=1, triple_joint_passes=1)
        self.assertTrue(np.array_equal(again.codes, self.mixed_triple.codes))
        self.assertTrue(
            np.array_equal(again.codebooks, self.mixed_triple.codebooks))

    def test_weighted_triple_guard(self):
        rng = np.random.default_rng(1)
        moments = np.exp(rng.standard_normal(256))

        def weighted(rep):
            return float((moments * (
                codec.decode_additive_reference(rep) - self.w) ** 2
            ).mean())

        multi = codec.train_additive_multirestart(
            self.w, stages=3, sample_size=4096, iterations=5, restarts=4,
            moments=moments, init="mixed", joint_passes=1,
            triple_joint_passes=1)
        single = _single(self.w, 3, triple_joint_passes=1, moments=moments)
        self.assertLessEqual(weighted(multi), weighted(single))
        self.assertTrue(np.isfinite(multi.codebooks.astype(np.float32)).all())

    def test_validation(self):
        for kwargs in ({"triple_joint_passes": -1},
                       {"triple_shortlist": 0},
                       {"triple_shortlist": codec.MAX_CODEBOOK_K + 1},
                       # shortlist inválida mesmo com triple desligado
                       {"triple_joint_passes": 0, "triple_shortlist": 0}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                codec.train_additive_multirestart(
                    self.w, stages=3, sample_size=1024, iterations=1,
                    restarts=2, **kwargs)
        with self.assertRaises((TypeError, ValueError)):
            codec.train_additive_multirestart(
                self.w, stages=3, sample_size=1024, iterations=1,
                restarts=2, triple_joint_passes=1.5)  # type: ignore[arg-type]


@unittest.skipIf(np is None, "numpy not installed")
class Feature025BenchmarkSmokeTests(unittest.TestCase):
    def test_benchmark_smoke(self):
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run(
                [sys.executable, str(root / "benchmarks" / "feature025.py"),
                 "--size", "128", "--batch", "8", "--trials", "1",
                 "--out-dir", tmp],
                capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stderr)
            report = json.loads(
                (Path(tmp) / "feature025.json").read_text())
            self.assertEqual(
                set(report["variants"]),
                {f"additive{s}_{v}" for s in (3, 4) for v in
                 ("multirestart4_mixed_joint1_triplejoint0",
                  "multirestart4_mixed_joint1_triplejoint1")})
            self.assertIn("Synthetic", report["disclosure"])
            v = report["variants"]
            for stages in (3, 4):
                self.assertEqual(
                    v[f"additive{stages}_multirestart4_mixed_joint1_"
                      "triplejoint1"]["artifact_bytes"],
                    v[f"additive{stages}_multirestart4_mixed_joint1_"
                      "triplejoint0"]["artifact_bytes"])
                # Último passo guardado: nunca pior na mesma taxa.
                self.assertLessEqual(
                    v[f"additive{stages}_multirestart4_mixed_joint1_"
                      "triplejoint1"]["weight_mse"],
                    v[f"additive{stages}_multirestart4_mixed_joint1_"
                      "triplejoint0"]["weight_mse"])
