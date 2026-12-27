import os, random, shutil, tempfile, unittest
from hpsi.memory import moe_stream as moe


class MoEStreamTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.experts = moe.gen_experts(16, 32 << 10)
        rng = random.Random(3)
        self.hiddens = [[rng.uniform(-1, 1) for _ in range(16)]
                        for _ in range(32)]

    def tearDown(self):
        shutil.rmtree(self.dir)

    def _run(self, prefetch=True, budget=128 << 10):
        s = moe.MoEStreamer(os.path.join(self.dir, "m.bin"), self.experts,
                            budget_bytes=budget, topk=2)
        try:
            return s.run(self.hiddens, prefetch=prefetch)
        finally:
            s.close()

    def test_budget_never_exceeded_and_tok_s_measured(self):
        _, m = self._run()
        self.assertLessEqual(m["peak_resident_bytes"], m["budget_bytes"])
        self.assertGreater(m["tokens_per_second"], 0)
        self.assertEqual(m["tokens"], 32)
        self.assertIsNotNone(m["bytes_per_token"])

    def test_prefetch_same_results_as_no_prefetch(self):
        r1, m1 = self._run(prefetch=True)
        r2, _ = self._run(prefetch=False)
        self.assertEqual(r1, r2)
        self.assertEqual(m1["prefetch_accuracy"], 1.0)

    def test_sparse_bytes_below_dense(self):
        # top-2/16 experts: bytes read << tokens * all experts
        _, m = self._run()
        dense = 32 * 16 * (32 << 10)
        self.assertLess(m["bytes_read"], dense // 4)

    def test_determinism(self):
        _, m1 = self._run()
        _, m2 = self._run()
        self.assertEqual(m1["result_sha256"], m2["result_sha256"])

    def test_top_k_validation(self):
        with self.assertRaises(ValueError):
            moe.top_k([1.0, 2.0], 3)


if __name__ == "__main__":
    unittest.main()
