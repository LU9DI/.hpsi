"""Feature 026: entropia conjunta entre estágios adjacentes.

Pares com MI conhecida (idênticos, independentes), viés plug-in
com correção Miller-Madow sem clamp, agregados em cadeia; somente
leitura, sem formato/kernel e sem claim real (D-15 G0 não aprovado).
"""

from __future__ import annotations

import json
import math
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


def _additive_rep(codes, k):
    codes = np.asarray(codes, dtype=np.uint8)
    stages = codes.shape[0]
    return codec.AdditiveRepresentation(
        codes=codes,
        codebooks=np.zeros((stages, k, 2), dtype=np.float16),
        shape=(codes.shape[1], codes.shape[2] * 2), dim=2)


@unittest.skipIf(np is None, "numpy not installed")
class JointCodeUsageStatsTests(unittest.TestCase):
    def test_identical_stages_mi_equals_entropy(self):
        rep = _additive_rep([[[0, 1], [2, 3]], [[0, 1], [2, 3]]], k=4)
        stats = codec.joint_code_usage_stats(rep)
        pair = stats["pairs"][0]
        self.assertEqual(pair["joint_entropy_bits_per_code"], 2.0)
        self.assertEqual(pair["conditional_entropy_bits_per_code"], 0.0)
        self.assertEqual(pair["mutual_information_bits_per_code"], 2.0)
        self.assertEqual(pair["joint_bins_used"], 4)
        self.assertEqual(pair["joint_bins_total"], 16)
        # Chain floor: H(s0) only, per weight (dim 2).
        self.assertEqual(stats["independent_floor_bits_per_weight"], 2.0)
        self.assertEqual(stats["chain_floor_bits_per_weight"], 1.0)
        self.assertEqual(stats["joint_gain_bits_per_weight"], 1.0)

    def test_independent_grid_zero_mi_mm_negative_unclamped(self):
        rep = _additive_rep([[[0, 0], [1, 1]], [[0, 1], [0, 1]]], k=2)
        pair = codec.joint_code_usage_stats(rep)["pairs"][0]
        self.assertEqual(pair["joint_entropy_bits_per_code"], 2.0)
        self.assertEqual(pair["mutual_information_bits_per_code"], 0.0)
        # MM: MI - [(4-1)-(2-1)-(2-1)] / (2*4*ln2) = -1/(8 ln2).
        self.assertAlmostEqual(
            pair["mutual_information_mm_bits_per_code"],
            -1.0 / (8.0 * math.log(2.0)))
        self.assertLess(pair["mutual_information_mm_bits_per_code"], 0.0)

    def test_single_stage_no_pairs_chain_equals_independent(self):
        rep = _additive_rep([[[0, 0], [1, 2]]], k=4)
        stats = codec.joint_code_usage_stats(rep)
        self.assertEqual(stats["pairs"], [])
        self.assertEqual(stats["chain_floor_bits_per_weight"],
                         stats["independent_floor_bits_per_weight"])
        self.assertEqual(stats["joint_gain_bits_per_weight"], 0.0)

    def test_three_stages_two_pairs_gain_is_sum_of_mi(self):
        codes = [[[0, 1], [2, 3]]] * 3
        stats = codec.joint_code_usage_stats(_additive_rep(codes, k=4))
        self.assertEqual(len(stats["pairs"]), 2)
        self.assertAlmostEqual(
            stats["joint_gain_bits_per_weight"] * 2,
            sum(p["mutual_information_bits_per_code"]
                for p in stats["pairs"]))
        self.assertLessEqual(stats["chain_floor_bits_per_weight"],
                             stats["independent_floor_bits_per_weight"])

    def test_read_only_and_deterministic(self):
        rep = _additive_rep([[[0, 1], [2, 3]], [[3, 2], [1, 0]]], k=4)
        before = rep.codes.copy()
        first = codec.joint_code_usage_stats(rep)
        second = codec.joint_code_usage_stats(rep)
        self.assertEqual(first, second)
        self.assertTrue(np.array_equal(rep.codes, before))

    def test_invalid_type_rejected(self):
        codebook = codec.CodebookRepresentation(
            codes=np.array([[0, 1]], dtype=np.uint8),
            codebook=np.zeros((2, 2), dtype=np.float16),
            shape=(1, 4), dim=2)
        for bad in (None, 1, "rep", codebook):
            with self.assertRaises(ValueError):
                codec.joint_code_usage_stats(bad)  # type: ignore[arg-type]


@unittest.skipIf(np is None, "numpy not installed")
class Feature026BenchmarkSmokeTests(unittest.TestCase):
    def test_benchmark_smoke(self):
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run(
                [sys.executable, str(root / "benchmarks" / "feature026.py"),
                 "--size", "128", "--batch", "8", "--trials", "1",
                 "--out-dir", tmp],
                capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stderr)
            report = json.loads(
                (Path(tmp) / "feature026.json").read_text())
            self.assertEqual(set(report["variants"]),
                             {"additive2", "additive4"})
            self.assertIn("Synthetic", report["disclosure"])
            for stages, v in ((2, report["variants"]["additive2"]),
                              (4, report["variants"]["additive4"])):
                joint = v["joint_code_usage"]
                self.assertEqual(len(joint["pairs"]), stages - 1)
                self.assertLessEqual(
                    joint["chain_floor_bits_per_weight"],
                    joint["independent_floor_bits_per_weight"] + 1e-12)
                for pair in joint["pairs"]:
                    self.assertIn("shuffle_mi_bits_per_code", pair)
                    self.assertGreaterEqual(
                        pair["mutual_information_bits_per_code"], -1e-12)
