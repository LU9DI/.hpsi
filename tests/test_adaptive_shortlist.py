"""Feature 016: shortlist adaptativa no refinamento triplo.

Sintético apenas; nenhum fixture real (D-15 G0 bloqueado), nenhuma
mudança de formato ou de taxa. Default (adaptive=False) é a 015.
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
class AdaptiveShortlistTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = codec.generate_matrix(128, 256, seed=7)
        cls.codebooks = {
            stages: codec.train_additive_codebooks(
                cls.w, stages=stages, sample_size=4096, iterations=5)
            for stages in (2, 3, 4)
        }

    def _beam_pair(self, stages):
        beam = codec.encode_additive_beam(
            self.w, self.codebooks[stages], beam_width=8)
        return codec.refine_additive_pairs(
            self.w, beam, passes=1, shortlist=16)

    def test_never_worse_than_input_and_same_rate(self):
        for stages in (3, 4):
            rep = self._beam_pair(stages)
            refined = codec.refine_additive_triples(
                self.w, rep, passes=2, shortlist=8, adaptive=True)
            self.assertLessEqual(_mse(self.w, refined), _mse(self.w, rep))
            self.assertEqual(refined.codes.nbytes, rep.codes.nbytes)
            self.assertEqual(refined.codebooks.nbytes,
                             rep.codebooks.nbytes)
            self.assertTrue(np.array_equal(refined.codebooks,
                                           rep.codebooks))

    def test_actually_improves_over_beam_pair(self):
        for stages in (3, 4):
            rep = self._beam_pair(stages)
            refined = codec.refine_additive_triples(
                self.w, rep, adaptive=True)
            self.assertLess(_mse(self.w, refined), _mse(self.w, rep))

    def test_adaptive_beats_fixed_at_same_budget_on_fixture(self):
        # Medido no protótipo/benchmark sintético; não é invariante
        # geral (FR-002), é o comportamento neste fixture rotulado.
        for stages in (3, 4):
            rep = self._beam_pair(stages)
            fixed = codec.refine_additive_triples(
                self.w, rep, passes=1, shortlist=8)
            adapt = codec.refine_additive_triples(
                self.w, rep, passes=1, shortlist=8, adaptive=True)
            self.assertLessEqual(_mse(self.w, adapt),
                                 _mse(self.w, fixed) * (1 + 1e-9))

    def test_smaller_budget_still_improves(self):
        rep = self._beam_pair(4)
        adapt6 = codec.refine_additive_triples(
            self.w, rep, passes=1, shortlist=6, adaptive=True)
        self.assertLess(_mse(self.w, adapt6), _mse(self.w, rep))

    def test_weighted_never_worse_in_weighted_distortion(self):
        rng = np.random.default_rng(1)
        moments = np.exp(rng.standard_normal(256))
        beam = codec.encode_additive_beam(
            self.w, self.codebooks[4], beam_width=8, moments=moments)
        pair = codec.refine_additive_pairs(
            self.w, beam, passes=1, shortlist=16, moments=moments)
        refined = codec.refine_additive_triples(
            self.w, pair, passes=2, shortlist=8, moments=moments,
            adaptive=True)
        self.assertLessEqual(
            codec._additive_weighted_distortion(
                self.w, refined, moments),
            codec._additive_weighted_distortion(self.w, pair, moments))

    def test_fewer_than_three_stages_returns_input(self):
        rep = codec.encode_additive(self.w, self.codebooks[2])
        self.assertIs(codec.refine_additive_triples(
            self.w, rep, adaptive=True), rep)

    def test_deterministic(self):
        rep = self._beam_pair(4)
        a = codec.refine_additive_triples(
            self.w, rep, passes=2, adaptive=True)
        b = codec.refine_additive_triples(
            self.w, rep, passes=2, adaptive=True)
        self.assertTrue(np.array_equal(a.codes, b.codes))

    def test_validation(self):
        rep = self._beam_pair(4)
        for bad in (1, 0, "yes", None):
            with self.assertRaises(TypeError):
                codec.refine_additive_triples(
                    self.w, rep, adaptive=bad)  # type: ignore[arg-type]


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
                 ("beam_pair", "beam_pair_triple8",
                  "beam_pair_triple8_adaptive",
                  "beam_pair_triple6_adaptive")})
            self.assertIn("Synthetic", report["disclosure"])
            v = report["variants"]
            for stages in (3, 4):
                for variant in ("beam_pair_triple8_adaptive",
                                "beam_pair_triple6_adaptive"):
                    self.assertLessEqual(
                        v[f"additive{stages}_{variant}"]["weight_mse"],
                        v[f"additive{stages}_beam_pair"]["weight_mse"])
                    self.assertEqual(
                        v[f"additive{stages}_{variant}"]["artifact_bytes"],
                        v[f"additive{stages}_beam_pair"]["artifact_bytes"])
