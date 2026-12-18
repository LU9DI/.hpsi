import unittest

from hpsi.block_summary_index import benchmark, build_index, search


class BlockSummaryIndexTests(unittest.TestCase):
    def test_opt_in_fail_closed(self):
        with self.assertRaises(ValueError):
            build_index([(b"x", [1.0])])
        with self.assertRaises(ValueError):
            benchmark()

    def test_opens_only_topk(self):
        blocks = [(bytes([i]) * 64, [float(i == j) for j in range(8)])
                  for i in range(8)]
        index = build_index(blocks, sketch_dim=4, enabled=True)
        opened = []
        got = search(index, [1.0] + [0.0] * 7, k=2,
                     opener=lambda b: opened.append(b) or blocks[b][0],
                     enabled=True)
        self.assertEqual(len(opened), 2)
        self.assertEqual(got["opened_bytes"], 128)
        self.assertLess(index.index_bytes, index.payload_bytes)

    def test_benchmark_gate(self):
        m = benchmark(enabled=True)
        print(m)
        self.assertGreaterEqual(m["precision_at_10"], 0.80)
        self.assertLessEqual(m["opened_fraction"], 0.05)
        self.assertLessEqual(m["overhead_fraction"], 0.08)
        self.assertLess(m["selective_median_ms"], m["exhaustive_median_ms"])
        self.assertTrue(m["passed"])


if __name__ == "__main__":
    unittest.main()
