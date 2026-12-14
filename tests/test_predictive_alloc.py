import sys, tempfile, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
from test_experimental_pipeline import synthetic_weights
from predictive_alloc import verdict
from hpsi.experimental_pipeline import (
    encode_model, load_encoded, residual_names, select_coded_subset,
    write_encoded)


class TestPredictiveAlloc(unittest.TestCase):
    def test_exact_dp_beats_greedy_ratio(self):
        # Greedy by delta/saving picks a+b (0.011); exact picks c (0.010).
        cands = [dict(name="a", saving_bytes=60, predicted_delta=0.005),
                 dict(name="b", saving_bytes=60, predicted_delta=0.006),
                 dict(name="c", saving_bytes=100, predicted_delta=0.010)]
        sel = select_coded_subset(cands, 100)
        self.assertEqual(sel["selected"], ["c"])
        self.assertEqual(sel["saving_bytes"], 100)

    def test_minimal_downgrade_tiebreak_and_unreachable(self):
        cands = [dict(name="a", saving_bytes=100, predicted_delta=0.01),
                 dict(name="b", saving_bytes=50, predicted_delta=0.0)]
        sel = select_coded_subset(cands, 100)
        self.assertEqual(sel["selected"], ["a"])  # no extra downgrade
        with self.assertRaises(ValueError):
            select_coded_subset(cands, 10_000)

    def test_coded_qkv_roundtrip_residual_partition(self):
        weights = synthetic_weights()
        enc = encode_model(weights, np.arange(32) % 64, stages=2,
                           group=128, sample_size=4096, iterations=3,
                           coded_qkv_layers=(0,), qkv_stages=3)
        self.assertEqual(enc.effective_residual, ())
        self.assertIn(residual_names(1)[0], enc.reps)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.hpsi"; write_encoded(path, enc)
            model = load_encoded(path)
        self.assertEqual(model.residual, ())
        ppl, _ = model.perplexity(np.arange(16) % 64)
        self.assertTrue(np.isfinite(ppl) and ppl > 1)
        self.assertEqual(int(model.stats.dense_weight_bytes_materialized), 0)
        self.assertEqual(model.linears_payload_bytes,
                         enc.linears_payload_bytes)

    def test_verdict_thresholds(self):
        _, checks, passed = verdict(5.0, 5.2, 2.25, 0, 100, 200)
        self.assertTrue(passed and all(checks.values()))
        for args in [(5.0, 5.3, 2.25, 0, 100, 200),
                     (5.0, 5.2, 2.1, 0, 100, 200),
                     (5.0, 5.2, 2.25, 8, 100, 200),
                     (5.0, 5.2, 2.25, 0, 200, 200)]:
            self.assertFalse(verdict(*args)[2])
        # Cycle 3 threshold: 2.25x passes 2.2 but fails pre-fixed 2.6.
        self.assertFalse(verdict(5.0, 5.2, 2.25, 0, 100, 200, 2.6)[2])
        self.assertTrue(verdict(5.0, 5.2, 2.65, 0, 100, 200, 2.6)[2])


if __name__ == "__main__":
    unittest.main()
