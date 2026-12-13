import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature094 import sweep
class TestEncodeShare(unittest.TestCase):
    def test_sweep(self):
        out = sweep({"a": {"count": 2, "encode_s": 3.0},
                     "b": {"count": 1, "encode_s": 6.0}})
        self.assertEqual(out["total_encode_s"], 12.0)
        self.assertEqual(out["share_by_shape"], {"a": 0.5, "b": 0.5})
        with self.assertRaises(ValueError):
            sweep({})
if __name__ == "__main__":
    unittest.main()
