import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature097 import required
class TestUniformRequired(unittest.TestCase):
    def test_required(self):
        out = required(600.0, targets_s=(300, 60))
        self.assertEqual(out["by_target_s"]["300"]["required_uniform_speedup"], 2.0)
        self.assertEqual(out["by_target_s"]["60"]["required_uniform_speedup"], 10.0)
        with self.assertRaises(ValueError):
            required(600.0, targets_s=(600,))
if __name__ == "__main__":
    unittest.main()
