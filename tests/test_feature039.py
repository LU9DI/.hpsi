"""Feature 039: joint_entry excess-gain arithmetic (synthetic)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent
                       / "benchmarks"))

from feature039 import joint_entry
from hpsi import codec


def _rep(stages=3):
    rng = np.random.default_rng(0)
    w = rng.standard_normal((128, 256)).astype(np.float32)
    cb = codec.train_additive_codebooks(
        w, stages=stages, sample_size=4096, iterations=3,
        init="kmeans++")
    return codec.encode_additive_beam(w, cb, beam_width=4)


class TestFeature039(unittest.TestCase):
    def test_excess_is_plugin_minus_shuffle(self):
        rep = _rep()
        j = joint_entry(rep)
        self.assertEqual(len(j["pairs"]), rep.stages - 1)
        total = 0.0
        for p in j["pairs"]:
            self.assertAlmostEqual(
                p["excess_mi_bits_per_code"],
                p["mutual_information_bits_per_code"]
                - p["shuffle_mi_bits_per_code"], places=12)
            self.assertGreaterEqual(
                p["shuffle_mi_bits_per_code"], -1e-9)
            total += p["excess_mi_bits_per_code"]
        self.assertAlmostEqual(
            j["excess_joint_gain_bits_per_weight"],
            total / rep.dim, places=12)
        self.assertLessEqual(
            j["chain_floor_bits_per_weight"],
            j["independent_floor_bits_per_weight"] + 1e-12)

    def test_deterministic_shuffle_seed(self):
        rep = _rep(stages=2)
        a = joint_entry(rep)["pairs"][0]["shuffle_mi_bits_per_code"]
        b = joint_entry(rep)["pairs"][0]["shuffle_mi_bits_per_code"]
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
