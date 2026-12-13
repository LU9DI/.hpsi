import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature065 import kv_bytes
from feature066 import bytes_per_token
from feature067 import bytes_per_token_batch, crossover_batch

class TestBatchAmortization(unittest.TestCase):
    def test_amortizes_weights_only(self):
        w = 359_000_000
        # Batch 1 reproduces the 066 traffic exactly.
        self.assertEqual(bytes_per_token_batch(1, 2048, w),
                         bytes_per_token(2048, w))
        # Larger batch strictly reduces bytes/token toward the KV floor.
        seq = [bytes_per_token_batch(b, 2048, w) for b in (1, 2, 4, 8, 32)]
        self.assertEqual(seq, sorted(seq, reverse=True))
        self.assertGreater(seq[-1], kv_bytes(2048))
        # At crossover, weights/batch equals KV: total is 2*KV.
        c = crossover_batch(2048, w)
        self.assertAlmostEqual(bytes_per_token_batch(c, 2048, w),
                               2 * kv_bytes(2048))
        with self.assertRaises(ValueError):
            bytes_per_token_batch(0, 2048, w)
        with self.assertRaises(ValueError):
            crossover_batch(2048, 0)

if __name__ == "__main__":
    unittest.main()
