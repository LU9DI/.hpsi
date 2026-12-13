import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature076 import outlier_split_bytes, true_bytes_per_elem

class TestKvOverhead(unittest.TestCase):
    def test_scale_overhead_accounted(self):
        self.assertAlmostEqual(true_bytes_per_elem(8, 1024), 1.0 + 2 / 1024)
        self.assertAlmostEqual(true_bytes_per_elem(4, 32), 0.5 + 2 / 32)
        self.assertGreater(outlier_split_bytes(4, 0.02, 1024),
                           true_bytes_per_elem(4, 1024))
        with self.assertRaises(ValueError):
            true_bytes_per_elem(3, 128)
        with self.assertRaises(ValueError):
            outlier_split_bytes(4, 1.0, 1024)

if __name__ == "__main__":
    unittest.main()
