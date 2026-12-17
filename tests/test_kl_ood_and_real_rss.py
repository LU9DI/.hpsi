"""Gate tests: KL OOD non-degradation + real-RSS harness (2026-12-17).

Pre-registered in docs/decisions/2026-12-17-kl-ood-rss-
preregistration.md. Synthetic only; the real-container RSS number
requires running benchmarks/lazy_loader_real_rss_bench.py where a
real container exists (outside Git).
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))

from hpsi.writer import TensorInput, build_container
from kl_ood_bench import evaluate, ood_transforms
from kl_pv_tuning_bench import build
from lazy_loader_real_rss_bench import main as rss_main
from lazy_loader_real_rss_bench import measure


class TestKlOod(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = evaluate()

    def test_preregistered_ood_gate(self):
        r = self.result
        for name, sh in r["shifts"].items():
            if not sh["gate_pass"]:
                print(f"::error title=KL OOD shift {name}::"
                      + json.dumps(sh))
        if r["pooled_kl_after"] > r["pooled_kl_before"] + 0.01:
            print("::error title=KL OOD pooled::" + json.dumps(
                {k: r[k] for k in ("pooled_kl_before",
                                   "pooled_kl_after")}))
        self.assertEqual(r["bytes_before"], r["bytes_after"])
        self.assertTrue(r["codes_unchanged"])
        self.assertEqual(
            set(r["shifts"]),
            {"mean_shift", "variance_reversal", "coordinate_permutation",
             "heavy_tail", "scale_2x"})
        for name, s in r["shifts"].items():
            with self.subTest(shift=name):
                self.assertLessEqual(
                    s["kl_after"],
                    s["kl_before"] + max(0.02, 0.10 * s["kl_before"]))
                self.assertGreaterEqual(
                    s["argmax_after"], s["argmax_before"] - 0.03)
        self.assertLessEqual(r["pooled_kl_after"],
                             r["pooled_kl_before"] + 0.01)
        self.assertTrue(r["gate_pass"])

    def test_transforms_deterministic_and_actually_shifted(self):
        _, x_cal, x_held, _ = build()
        a = ood_transforms(x_held, x_cal)
        b = ood_transforms(x_held, x_cal)
        for name in a:
            self.assertTrue(np.array_equal(a[name], b[name]), name)
            self.assertEqual(a[name].shape, x_held.shape)
            self.assertTrue(np.isfinite(a[name]).all(), name)
            self.assertFalse(np.array_equal(a[name], x_held), name)


class TestRealRssHarness(unittest.TestCase):
    def _container(self, directory: str) -> Path:
        tensors = [
            TensorInput(
                name=f"layer{i}.weight", shape=(64 * 1024,), dtype="u8",
                data=bytes((i * 37 + j) % 251 for j in range(64 * 1024)))
            for i in range(8)
        ]
        path = Path(directory) / "synthetic.hpsi"
        path.write_bytes(build_container(tensors, block_size=16 * 1024))
        return path

    def test_measure_synthetic_container_file(self):
        with tempfile.TemporaryDirectory() as d:
            result = measure(self._container(d))
        if not result["gate_pass"]:
            print("::error title=RSS harness gate::"
                  + json.dumps(result, default=str))
        for i, p in enumerate(result["passes"]):
            if p["bytes_read"] > result["payload_bytes"]:
                print(f"::error title=RSS pass {i} bytes::"
                      + json.dumps(p))
        self.assertTrue(result["hash_identical"])
        self.assertTrue(result["gate_pass"])
        self.assertEqual(result["dense_reconstructed_bytes"], 0)
        self.assertEqual(result["budget_bytes"],
                         result["payload_bytes"] // 16)
        for p in result["passes"]:
            self.assertLessEqual(p["peak_resident_bytes"],
                                 result["budget_bytes"])
            self.assertLessEqual(p["bytes_read"],
                                 result["payload_bytes"])

    def test_missing_container_no_invented_numbers(self):
        with self.assertRaises(FileNotFoundError):
            measure("/nonexistent/container.hpsi")
        self.assertEqual(rss_main(["/nonexistent/container.hpsi"]), 2)


if __name__ == "__main__":
    unittest.main()
