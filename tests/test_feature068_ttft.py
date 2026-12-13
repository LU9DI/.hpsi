import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature068 import ttft_s

class TestTtft(unittest.TestCase):
    def test_ttft_scales_with_prompt(self):
        self.assertAlmostEqual(ttft_s(16, 2.28, 1.40), 3.68)
        self.assertAlmostEqual(ttft_s(1024, 2.28, 1.40), 64 * 2.28 + 1.40)
        seq = [ttft_s(p, 2.28, 1.40) for p in (16, 512, 8192)]
        self.assertEqual(seq, sorted(seq))
        with self.assertRaises(ValueError):
            ttft_s(0, 2.28, 1.40)
        with self.assertRaises(ValueError):
            ttft_s(16, 0, 1.40)

if __name__ == "__main__":
    unittest.main()
