import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
import greedy_alloc as G

class TestGreedyAlloc(unittest.TestCase):
    def test_thresholds_fixed(self):
        self.assertEqual((G.MAX_PPL_DEGRADATION, G.MIN_COMPRESSION), (0.05, 2.2))
    def test_greedy_respects_budget_and_benefit_per_byte(self):
        names = ["a", "b"]
        shapes = {"a": (512, 512), "b": (512, 512)}
        deltas = {"a": [0.10, 0.09, 0.08, 0.07, 0.0],
                  "b": [0.10, 0.01, 0.009, 0.008, 0.0]}
        base = 2 * G.artifact_bytes((512, 512), 4)
        step = G.artifact_bytes((512, 512), 5) - G.artifact_bytes((512, 512), 4)
        idx, total = G.greedy(names, shapes, deltas, base + step)
        self.assertEqual(idx, {"a": 0, "b": 1})  # b has 9x benefit/byte
        self.assertLessEqual(total, base + step)
    def test_greedy_never_exceeds_budget_full(self):
        names = ["a"]; shapes = {"a": (1536, 512)}
        deltas = {"a": [0.5, 0.4, 0.3, 0.2, 0.0]}
        budget = G.artifact_bytes((1536, 512), 6)
        idx, total = G.greedy(names, shapes, deltas, budget)
        self.assertLessEqual(total, budget)
        self.assertEqual(idx["a"], 2)
    def test_greedy_spends_budget_despite_negative_gain(self):
        idx, total = G.greedy(["a"], {"a": (512, 512)},
                              {"a": [-0.01, -0.005, 0.0, 0.0, 0.0]},
                              G.artifact_bytes((512, 512), 6))
        self.assertEqual(idx["a"], 2)
    def test_verdict_boundaries(self):
        self.assertTrue(G.verdict(10.0, 10.49, 2.2, 0, 100, 1000)[2])
        self.assertFalse(G.verdict(10.0, 10.51, 2.5, 0, 100, 1000)[2])
        self.assertFalse(G.verdict(10.0, 10.4, 2.19, 0, 100, 1000)[2])
        self.assertFalse(G.verdict(10.0, 10.4, 2.5, 1, 100, 1000)[2])
        self.assertFalse(G.verdict(10.0, 10.4, 2.5, 0, 1000, 1000)[2])

if __name__ == "__main__":
    unittest.main()
