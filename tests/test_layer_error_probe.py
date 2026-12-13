"""Per-tensor probe: attribution math + pre-registered verdict.
Synthetic only; no fixture, no download, no G0 claim."""
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
try:
    import numpy as np
except ImportError:
    np = None


def _load():
    spec = importlib.util.spec_from_file_location(
        "layer_error_probe", ROOT / "benchmarks" / "layer_error_probe.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


@unittest.skipIf(np is None, "numpy not installed")
class LayerErrorProbeTests(unittest.TestCase):
    def test_ranking_shares_and_verdict(self):
        P = _load()
        W = {f"t{i}": np.ones((4, 8), np.float32) for i in range(5)}
        base, rows, v = P.probe(
            W, list(W),
            lambda w: float(sum((5 - i) * ((w[f"t{i}"] - 1) ** 2).mean()
                                for i in range(5))),
            lambda n, w: (np.zeros_like(w), dict(dense_bytes=0)))
        self.assertEqual([r["tensor"] for r in rows],
                         ["t0", "t1", "t2", "t3", "t4"])
        self.assertAlmostEqual(rows[0]["rel_mse"], 1.0)
        # deltas 5,4,3,2,1 -> top3 share 12/15 >= 0.5
        self.assertAlmostEqual(v["top_share"], 12 / 15)
        self.assertTrue(v["targeting_justified"])

    def test_uniform_and_dense_fail_criterion(self):
        P = _load()
        rows = [dict(delta_nll=1.0, dense_bytes=0) for _ in range(10)]
        self.assertFalse(P.verdict(rows)["targeting_justified"])  # 0.3 < 0.5
        rows[0]["dense_bytes"] = 8
        rows = rows[:3]
        v = P.verdict(rows)
        self.assertFalse(v["dense_ok"]); self.assertFalse(v["targeting_justified"])
        self.assertFalse(P.verdict([])["targeting_justified"])

    def test_smoke_no_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run(
                [sys.executable, str(ROOT / "benchmarks/layer_error_probe.py"),
                 "--smoke", "--out-dir", tmp],
                capture_output=True, text=True, timeout=300)
            self.assertEqual(out.returncode, 0, out.stderr)
            r = json.loads((Path(tmp) / "layer_error_probe.json").read_text())
            self.assertTrue(r["smoke"]); self.assertEqual(len(r["rows"]), 4)
            self.assertTrue(all(x["dense_bytes"] == 0 for x in r["rows"]))


if __name__ == "__main__":
    unittest.main()
