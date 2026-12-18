import unittest

from hpsi.qwen_cont_batch import BatchRequest, ContinuousBatchScheduler


def sched(**kw):
    kw.setdefault("max_batch_seqs", 4)
    kw.setdefault("max_kv_tokens", 512)
    kw.setdefault("max_step_tokens", 128)
    return ContinuousBatchScheduler(enabled=True, **kw)


class TestContinuousBatch(unittest.TestCase):
    def test_opt_in_default_raises(self):
        with self.assertRaisesRegex(ValueError, "opt-in"):
            ContinuousBatchScheduler(
                max_batch_seqs=4, max_kv_tokens=512, max_step_tokens=128)

    def test_invalid_config_fail_closed(self):
        for kw in ({"max_batch_seqs": 0}, {"max_kv_tokens": -1},
                   {"max_step_tokens": 1.5}, {"max_batch_seqs": True}):
            with self.assertRaises(ValueError):
                sched(**kw)

    def test_oversized_request_rejected_at_submit(self):
        s = sched(max_kv_tokens=100)
        with self.assertRaisesRegex(ValueError, "rejected"):
            s.submit(BatchRequest("big", prompt_tokens=90, max_new_tokens=11))
        s.submit(BatchRequest("exact", prompt_tokens=90, max_new_tokens=10))
        s.run()
        self.assertTrue(s.done)

    def test_duplicate_and_invalid_requests_rejected(self):
        s = sched()
        s.submit(BatchRequest("a", 10, 5))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            s.submit(BatchRequest("a", 10, 5))
        with self.assertRaises(ValueError):
            s.submit(BatchRequest("b", 0, 5))
        with self.assertRaises(ValueError):
            s.submit(BatchRequest("", 10, 5))

    def test_single_request_exact_steps(self):
        s = sched()
        s.submit(BatchRequest("a", prompt_tokens=10, max_new_tokens=5))
        stats = s.run()
        self.assertEqual(stats.steps, 6)
        self.assertEqual((stats.decode_tokens, stats.prefill_tokens), (5, 10))
        self.assertEqual((s.finish_step("a"), s.first_token_step("a")), (6, 2))
        self.assertEqual(stats.kv_peak, 15)

    def test_chunked_prefill_bounds_step_work(self):
        s = sched(max_step_tokens=16)
        s.submit(BatchRequest("a", prompt_tokens=64, max_new_tokens=1))
        reports = [s.step() for _ in range(4)]
        self.assertEqual([r.prefill_tokens for r in reports], [16] * 4)
        self.assertTrue(all(not r.decoded_ids for r in reports))
        self.assertEqual(s.step().decoded_ids, ("a",))

    def test_continuous_admission_fills_freed_slot_same_step(self):
        s = sched(max_batch_seqs=2, max_step_tokens=1000)
        s.submit(BatchRequest("long", 10, 20))
        s.submit(BatchRequest("short", 10, 2))
        s.submit(BatchRequest("next", 10, 2))
        admitted_at = {}
        while not s.done:
            r = s.step()
            for rid in r.admitted_ids:
                admitted_at[rid] = r.step
        self.assertEqual(s.finish_step("short"), 3)
        self.assertEqual(admitted_at["next"], 3)
        self.assertLess(s.finish_step("next"), s.finish_step("long"))

    def test_kv_budget_never_exceeded_and_all_finish(self):
        s = sched(max_batch_seqs=8, max_kv_tokens=200, max_step_tokens=64)
        for i in range(12):
            s.submit(BatchRequest(f"r{i}", prompt_tokens=40, max_new_tokens=30))
        while not s.done:
            self.assertLessEqual(s.step().kv_tokens, 200)
        self.assertEqual(s.stats.finished, 12)
        self.assertEqual(s.stats.decode_tokens, 360)
        self.assertLessEqual(s.stats.kv_peak, 200)

    def test_preemption_youngest_first_and_progress(self):
        s = sched(max_batch_seqs=4, max_kv_tokens=130, max_step_tokens=1000)
        s.submit(BatchRequest("old", prompt_tokens=60, max_new_tokens=20))
        s.submit(BatchRequest("young", prompt_tokens=60, max_new_tokens=20))
        stats = s.run()
        self.assertGreaterEqual(stats.preemptions, 1)
        self.assertLess(s.finish_step("old"), s.finish_step("young"))
        self.assertEqual(stats.decode_tokens, 40)

    def test_strict_fcfs_no_skipping(self):
        s = sched(max_batch_seqs=4, max_kv_tokens=100, max_step_tokens=1000)
        s.submit(BatchRequest("first", prompt_tokens=80, max_new_tokens=10))
        s.submit(BatchRequest("head", prompt_tokens=50, max_new_tokens=10))
        s.submit(BatchRequest("small", prompt_tokens=5, max_new_tokens=5))
        self.assertEqual(s.step().admitted_ids, ("first",))
        order = []
        while not s.done:
            order.extend(s.step().admitted_ids)
        self.assertEqual(order, ["head", "small"])

    def test_decode_priority_over_prefill(self):
        s = sched(max_batch_seqs=4, max_kv_tokens=1000, max_step_tokens=11)
        s.submit(BatchRequest("a", prompt_tokens=10, max_new_tokens=5))
        s.submit(BatchRequest("b", prompt_tokens=100, max_new_tokens=5))
        s.step()
        r = s.step()
        self.assertEqual(r.decoded_ids, ("a",))
        self.assertEqual(r.prefill_tokens, 10)

    def test_step_after_done_raises_and_determinism(self):
        def run_once():
            s = sched(max_kv_tokens=256, max_step_tokens=32)
            for i, (p, n) in enumerate([(30, 10), (50, 5), (20, 25), (64, 8)]):
                s.submit(BatchRequest(f"r{i}", p, n))
            stats = s.run()
            return (stats.steps, stats.preemptions, stats.kv_peak,
                    tuple(s.finish_step(f"r{i}") for i in range(4)))
        self.assertEqual(run_once(), run_once())
        s = sched()
        s.submit(BatchRequest("a", 5, 1))
        s.run()
        with self.assertRaises(RuntimeError):
            s.step()


if __name__ == "__main__":
    unittest.main()
