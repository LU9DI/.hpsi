import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
from predictive_alloc24 import MIN_COMPRESSION, select_allocation
from predictive_alloc import verdict


def opt(stages, saving, delta):
    return dict(stages=stages, saving_bytes=saving, predicted_delta=delta)


class TestAlloc24(unittest.TestCase):
    def test_dp_picks_multistage_over_binary_overshoot(self):
        # Binary 2x stage6 overshoots window; 3x stage10 fits exactly.
        options = {n: [opt(6, 900, 0.010), opt(10, 500, 0.004)]
                   for n in "abc"}
        sel = select_allocation(options, needed=1400, window=200)
        self.assertEqual(sel["saving_bytes"], 1500)
        self.assertTrue(all(s["stages"] == 10 for s in sel["selected"]))

    def test_window_and_unreachable(self):
        options = {"a": [opt(6, 900, -0.01)]}  # negative delta, overshoot
        with self.assertRaises(ValueError):
            select_allocation(options, needed=100, window=200)
        with self.assertRaises(ValueError):
            select_allocation(options, needed=5000, window=200)

    def test_threshold_24(self):
        self.assertEqual(MIN_COMPRESSION, 2.4)
        self.assertFalse(verdict(5.0, 5.2, 2.39, 0, 100, 200, 2.4)[2])
        self.assertTrue(verdict(5.0, 5.2, 2.41, 0, 100, 200, 2.4)[2])
        self.assertFalse(verdict(5.0, 5.26, 2.5, 0, 100, 200, 2.4)[2])


if __name__ == "__main__":
    unittest.main()
