"""Gate test: subprocess-isolated eager-vs-lazy real RSS (2026-12-17).

Pre-registered in benchmarks/lazy_loader_rss_subprocess_bench.py:
identical streamed hash, lazy peak resident <= payload/16 budget,
dense reconstructed = 0, and lazy current RSS at least payload/4
below eager current RSS (VmRSS; ru_maxrss inherited across exec), each mode in a fresh child process. Synthetic
32 MiB container only; no G9/GO claim. (CI rerun probe 2026-12-17:
first two runs failed with multiple annotations; checking whether
the failure is this gate or a flaky neighbouring gate.)
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))

from hpsi.writer import TensorInput, build_container
from lazy_loader_rss_subprocess_bench import main as rss_main
from lazy_loader_rss_subprocess_bench import measure


class TestLazyRssSubprocess(unittest.TestCase):
    def _container(self, directory: str) -> Path:
        base = bytes(range(256))
        tensors = [
            TensorInput(
                name=f"layer{i}.weight", shape=(4 * 1024 * 1024,),
                dtype="u8",
                data=(base[i:] + base[:i]) * (4 * 1024 * 1024 // 256))
            for i in range(8)
        ]
        path = Path(directory) / "synthetic32m.hpsi"
        path.write_bytes(build_container(tensors,
                                         block_size=256 * 1024))
        return path

    def test_lazy_peak_rss_below_eager(self):
        with tempfile.TemporaryDirectory() as d:
            result = measure(self._container(d))
        print("RSS subprocess result: " + json.dumps(
            {k: result[k] for k in (
                "payload_bytes", "budget_bytes", "hash_identical",
                "rss_saving_bytes",
                "rss_saving_fraction_of_payload", "gate_pass")}))
        print("eager rss_current_bytes=%d lazy rss_current_bytes=%d "
              "lazy peak_resident_bytes=%d" % (
                  result["eager"]["rss_current_bytes"],
                  result["lazy"]["rss_current_bytes"],
                  result["lazy"]["peak_resident_bytes"]))
        print("::warning title=RSS subprocess numbers::"
              + json.dumps(result, default=str))
        if not result["gate_pass"]:
            print("::error title=RSS subprocess gate::"
                  + json.dumps(result, default=str))
        self.assertTrue(result["hash_identical"])
        self.assertEqual(result["budget_bytes"],
                         result["payload_bytes"] // 16)
        self.assertLessEqual(result["lazy"]["peak_resident_bytes"],
                             result["budget_bytes"])
        self.assertEqual(
            result["lazy"]["dense_reconstructed_bytes"], 0)
        self.assertGreaterEqual(result["rss_saving_bytes"],
                                result["payload_bytes"] // 4)
        self.assertTrue(result["gate_pass"])

    def test_missing_container_no_invented_numbers(self):
        with self.assertRaises(FileNotFoundError):
            measure("/nonexistent/container.hpsi")
        self.assertEqual(rss_main(["/nonexistent/container.hpsi"]), 2)


if __name__ == "__main__":
    unittest.main()
