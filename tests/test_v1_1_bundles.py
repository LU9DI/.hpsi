"""CI bridge for v1.1 bundles: self-contained benchmark + serverless template."""
import json
import pathlib
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestV11Bundles(unittest.TestCase):
    def test_benchmark_runs_unmodified_and_passes(self):
        proc = subprocess.run(
            [sys.executable, "prefix-router/benchmark.py", "--json"],
            cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(report["gate"], "PASS")
        self.assertEqual(report["docs_dir"], "benchmark_docs")
        self.assertEqual(report["stale_hits_after_edit"], 0)
        self.assertGreaterEqual(report["hit_rate_all_turns_incl_cold"], 0.5)

    def test_prefix_router_suite(self):
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "discover",
             "-s", "prefix-router/tests", "-v"],
            cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertIn("Ran 34 tests", proc.stderr)
        self.assertIn("OK", proc.stderr)

    def test_serverless_suite(self):
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "discover",
             "-s", "serverless/tests", "-v"],
            cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertIn("Ran 6 tests", proc.stderr)
        self.assertIn("OK", proc.stderr)


if __name__ == "__main__":
    unittest.main()
