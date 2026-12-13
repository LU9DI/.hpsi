import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature082 import energy_j_per_token

class TestEnergy(unittest.TestCase):
    def test_energy(self):
        self.assertAlmostEqual(energy_j_per_token(15.0, 1.40), 21.0)
        self.assertAlmostEqual(energy_j_per_token(65.0, 0.2), 13.0)
        with self.assertRaises(ValueError):
            energy_j_per_token(0, 1.0)
        with self.assertRaises(ValueError):
            energy_j_per_token(15.0, 0)

if __name__ == "__main__":
    unittest.main()
