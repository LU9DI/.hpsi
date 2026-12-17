"""Unit tests for the whole-model G9 bench gates (no fixture needed).

The real paired measurement runs via docs/ci/whole-model-g9.yml
(install at .github/workflows/whole-model-g9.yml; Workflows
permission pending, see preregistration doc); here only the pre-registered verdict arithmetic
and the no-GO contract are pinned.
"""
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "whole_model_g9_bench", ROOT / "benchmarks/whole_model_g9_bench.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def _inputs(ppl=5.086, payload=18874368, dense=0, rss=500_000_000,
            container=122026740):
    enc = dict(container_bytes=container, fixture_bytes=166029852,
               fp16_linears_bytes=37748736)
    base = dict(ppl=5.050, peak_rss_bytes=rss)
    comp = dict(ppl=ppl, linears_payload_bytes=payload,
                dense_bytes_materialized=dense, peak_rss_bytes=rss)
    return enc, base, comp


class TestWholeModelG9Verdict(unittest.TestCase):
    def test_recorded_experimental_values_pass(self):
        deg, compression, checks, passed = bench.verdict(*_inputs())
        self.assertAlmostEqual(compression, 2.0)
        self.assertLess(deg, 0.05)
        self.assertTrue(all(checks.values()))
        self.assertTrue(passed)

    def test_each_gate_can_fail(self):
        for kwargs in (dict(ppl=6.0), dict(payload=30_000_000),
                       dict(dense=1), dict(rss=3 * 1024**3),
                       dict(container=200_000_000)):
            _, _, checks, passed = bench.verdict(*_inputs(**kwargs))
            self.assertFalse(passed, kwargs)
            self.assertFalse(all(checks.values()), kwargs)

    def test_thresholds_are_the_preregistered_ones(self):
        self.assertEqual(bench.MAX_PPL_DEGRADATION, 0.05)
        self.assertEqual(bench.MIN_COMPRESSION, 1.9)
        self.assertEqual(bench.MAX_PEAK_RSS_BYTES, 2 * 1024**3)
        self.assertEqual(bench.SEED, 20261217)


if __name__ == "__main__":
    unittest.main()
