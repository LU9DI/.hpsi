"""Feature 018: shortlist adaptativa no refinamento por pares.

Sintético apenas; nenhum fixture real (D-15 G0 bloqueado), nenhuma
mudança de formato ou de taxa. Default (adaptive=False) é a 013.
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
class AdaptivePairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = codec.generate_matrix(128, 256, seed=7)
        cls.codebooks = {
            stages: codec.train_additive_codebooks(
                cls.w, stages=stages, sample_size=4096, iterations=5)
            for stages in (1, 3, 4)
        }

    def _beam(self, stages):
        return codec.encode_additive_beam(
            self.w, self.codebooks[stages], beam_width=8)

    def test_never_worse_than_input_and_same_rate(self):
        for stages in (3, 4):
            beam = self._beam(stages)
            refined = codec.refine_additive_pairs(
                self.w, beam, passes=2, shortlist=16, adaptive=True)
            self.assertLessEqual(_mse(self.w, refined), _mse(self.w, beam))
            self.assertEqual(refined.codes.nbytes, beam.codes.nbytes)
            self.assertEqual(refined.codebooks.nbytes,
                             beam.codebooks.nbytes)
            self.assertTrue(np.array_equal(refined.codebooks,
                                           beam.codebooks))

    def test_actually_improves_over_beam(self):
        for stages in (3, 4):
            beam = self._beam(stages)
            refined = codec.refine_additive_pairs(
                self.w, beam, adaptive=True)
            self.assertLess(_mse(self.w, refined), _mse(self.w, beam))

    def test_adaptive_beats_fixed_at_same_budget_on_fixture(self):
        # Medido no protótipo/benchmark sintético; não é invariante
        # geral (FR-002), é o comportamento neste fixture rotulado.
        for stages in (3, 4):
            beam = self._beam(stages)
            fixed = codec.refine_additive_pairs(
                self.w, beam, passes=1, shortlist=16)
            adapt = codec.refine_additive_pairs(
                self.w, beam, passes=1, shortlist=16, adaptive=True)
            self.assertLessEqual(_mse(self.w, adapt),
                                 _mse(self.w, fixed) * (1 + 1e-9))

    def test_smaller_budget_still_improves(self):
        beam = self._beam(4)
        adapt12 = codec.refine_additive_pairs(
            self.w, beam, passes=1, shortlist=12, adaptive=True)
        self.assertLess(_mse(self.w, adapt12), _mse(self.w, beam))

    def test_weighted_never_worse_in_weighted_distortion(self):
        rng = np.random.default_rng(1)
        moments = np.exp(rng.standard_normal(256))
        beam = codec.encode_additive_beam(
            self.w, self.codebooks[4], beam_width=8, moments=moments)
        refined = codec.refine_additive_pairs(
            self.w, beam, passes=2, shortlist=16, moments=moments,
            adaptive=True)
        self.assertLessEqual(
            codec._additive_weighted_distortion(
                self.w, refined, moments),
            codec._additive_weighted_distortion(self.w, beam, moments))

    def test_single_stage_returns_input(self):
        rep = codec.encode_additive(self.w, self.codebooks[1])
        self.assertIs(codec.refine_additive_pairs(
            self.w, rep, adaptive=True), rep)

    def test_deterministic(self):
        beam = self._beam(4)
        a = codec.refine_additive_pairs(
            self.w, beam, passes=2, adaptive=True)
        b = codec.refine_additive_pairs(
            self.w, beam, passes=2, adaptive=True)
        self.assertTrue(np.array_equal(a.codes, b.codes))

    def test_validation(self):
        beam = self._beam(4)
        for bad in (1, 0, "yes", None):
            with self.assertRaises(TypeError):
                codec.refine_additive_pairs(
                    self.w, beam, adaptive=bad)  # type: ignore[arg-type]


@unittest.skipIf(np is None, "numpy not installed")
class Feature018BenchmarkSmokeTests(unittest.TestCase):
    def test_benchmark_smoke(self):
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run(
                [sys.executable, str(root / "benchmarks" / "feature018_adaptive_pair.py"),
                 "--size", "128", "--batch", "8", "--trials", "1",
                 "--out-dir", tmp],
                capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stderr)
            report = json.loads(
                (Path(tmp) / "feature018_adaptive_pair.json").read_text())
            self.assertEqual(
                set(report["variants"]),
                {f"additive{s}_{v}" for s in (3, 4) for v in
                 ("beam", "beam_pair16",
                  "beam_pair16_adaptive",
                  "beam_pair12_adaptive")})
            self.assertIn("Synthetic", report["disclosure"])
            v = report["variants"]
            for stages in (3, 4):
                for variant in ("beam_pair16_adaptive",
                                "beam_pair12_adaptive"):
                    self.assertLessEqual(
                        v[f"additive{stages}_{variant}"]["weight_mse"],
                        v[f"additive{stages}_beam"]["weight_mse"])
                    self.assertEqual(
                        v[f"additive{stages}_{variant}"]["artifact_bytes"],
                        v[f"additive{stages}_beam"]["artifact_bytes"])


if __name__ == "__main__":
    unittest.main()
