"""Feature 023: diagnóstico de entropia de uso dos códigos.

Distribuições conhecidas com entropia exata; somente leitura, sem
mudança de formato/taxa/kernel e sem fixture real (D-15 G0
bloqueado). O piso agregado é o de codificação entrópica
independente por estágio, sem overhead — diagnóstico, não formato.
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


def _codebook_rep(codes, k):
    codes = np.asarray(codes, dtype=np.uint8)
    return codec.CodebookRepresentation(
        codes=codes,
        codebook=np.zeros((k, 2), dtype=np.float16),
        shape=(codes.shape[0], codes.shape[1] * 2), dim=2)


@unittest.skipIf(np is None, "numpy not installed")
class CodeUsageStatsTests(unittest.TestCase):
    def test_uniform_is_fixed_rate_no_waste(self):
        stats = codec.code_usage_stats(
            _codebook_rep([[0, 1], [2, 3]], k=4))
        stage = stats["stages"][0]
        self.assertEqual(stage["entropy_bits_per_code"], 2.0)
        self.assertEqual(stage["waste_bits_per_code"], 0.0)
        self.assertEqual(stage["dead_centers"], 0)
        self.assertEqual(stage["perplexity"], 4.0)
        self.assertEqual(stats["waste_bits_per_weight"], 0.0)

    def test_single_code_zero_entropy_dead_centers(self):
        stats = codec.code_usage_stats(
            _codebook_rep([[1, 1], [1, 1]], k=4))
        stage = stats["stages"][0]
        self.assertEqual(stage["entropy_bits_per_code"], 0.0)
        self.assertEqual(stage["used_centers"], 1)
        self.assertEqual(stage["dead_centers"], 3)
        self.assertEqual(stage["perplexity"], 1.0)
        self.assertEqual(stats["fixed_bits_per_weight"], 1.0)
        self.assertEqual(stats["entropy_floor_bits_per_weight"], 0.0)
        self.assertEqual(stats["waste_bits_per_weight"], 1.0)

    def test_known_distribution_one_and_half_bits(self):
        # 50/25/25 over K=4: H = 1.5 bits, one dead center.
        stats = codec.code_usage_stats(
            _codebook_rep([[0, 0], [1, 2]], k=4))
        stage = stats["stages"][0]
        self.assertAlmostEqual(stage["entropy_bits_per_code"], 1.5)
        self.assertAlmostEqual(stage["waste_bits_per_code"], 0.5)
        self.assertEqual(stage["dead_centers"], 1)

    def test_additive_aggregates_per_weight(self):
        codes = np.array([[[0, 1], [2, 3]], [[0, 0], [0, 0]]],
                         dtype=np.uint8)  # (stages, m, n/dim)
        rep = codec.AdditiveRepresentation(
            codes=codes,
            codebooks=np.zeros((2, 4, 2), dtype=np.float16),
            shape=(2, 4), dim=2)
        stats = codec.code_usage_stats(rep)
        self.assertEqual(len(stats["stages"]), 2)
        self.assertEqual(stats["stages"][0]["entropy_bits_per_code"], 2.0)
        self.assertEqual(stats["stages"][1]["entropy_bits_per_code"], 0.0)
        # (2 + 2 fixed) / dim 2; floor (2 + 0) / 2.
        self.assertEqual(stats["fixed_bits_per_weight"], 2.0)
        self.assertEqual(stats["entropy_floor_bits_per_weight"], 1.0)
        self.assertEqual(stats["waste_bits_per_weight"], 1.0)

    def test_scaled_representation_single_stage(self):
        rep = codec.ScaledCodebookRepresentation(
            codes=np.array([[0, 0], [1, 2]], dtype=np.uint8),
            codebook=np.zeros((4, 2), dtype=np.float16),
            scales=np.ones((2, 2), dtype=np.float16),
            shape=(2, 4), dim=2, group=2)
        stats = codec.code_usage_stats(rep)
        self.assertEqual(len(stats["stages"]), 1)
        self.assertAlmostEqual(
            stats["stages"][0]["entropy_bits_per_code"], 1.5)

    def test_read_only_and_deterministic(self):
        rep = _codebook_rep([[0, 0], [1, 2]], k=4)
        before = rep.codes.copy()
        first = codec.code_usage_stats(rep)
        second = codec.code_usage_stats(rep)
        self.assertEqual(first, second)
        self.assertTrue(np.array_equal(rep.codes, before))

    def test_invalid_type_rejected(self):
        for bad in (None, 1, "rep", np.zeros((2, 2), dtype=np.uint8)):
            with self.assertRaises(ValueError):
                codec.code_usage_stats(bad)  # type: ignore[arg-type]


@unittest.skipIf(np is None, "numpy not installed")
class Feature023BenchmarkSmokeTests(unittest.TestCase):
    def test_benchmark_smoke(self):
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run(
                [sys.executable, str(root / "benchmarks" / "feature023.py"),
                 "--size", "128", "--batch", "8", "--trials", "1",
                 "--out-dir", tmp],
                capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stderr)
            report = json.loads(
                (Path(tmp) / "feature023.json").read_text())
            self.assertEqual(set(report["variants"]),
                             {"additive2", "additive4"})
            self.assertIn("Synthetic", report["disclosure"])
            for stages, v in ((2, report["variants"]["additive2"]),
                              (4, report["variants"]["additive4"])):
                usage = v["code_usage"]
                self.assertEqual(len(usage["stages"]), stages)
                self.assertLessEqual(
                    usage["entropy_floor_bits_per_weight"],
                    usage["fixed_bits_per_weight"])
                for stage in usage["stages"]:
                    self.assertEqual(
                        stage["used_centers"] + stage["dead_centers"],
                        stage["k"])
