import random
import unittest
from hpsi.loop_guard import LoopGuard


class TestLoopGuard(unittest.TestCase):
    def g(self, **kw):
        return LoopGuard(enabled=True, **kw)

    def test_opt_in_required(self):
        with self.assertRaises(ValueError):
            LoopGuard()
        with self.assertRaises(ValueError):
            LoopGuard(enabled=1)

    def test_invalid_config(self):
        for kw in (dict(max_period=0), dict(max_period=True),
                   dict(min_repeats=1), dict(min_repeats=2.5),
                   dict(max_token_id=-1)):
            with self.assertRaises(ValueError):
                self.g(**kw)

    def test_single_token_loop(self):
        v = self.g(min_repeats=4).feed_many([7, 8] + [9] * 10)
        self.assertTrue(v.detected)
        self.assertEqual((v.period, v.cycle, v.position), (1, (9,), 6))

    def test_period_three_fundamental(self):
        v = self.g(min_repeats=3).feed_many([1, 2, 3] * 6)
        self.assertTrue(v.detected)
        self.assertEqual(v.period, 3)
        self.assertEqual(v.position, 9)

    def test_below_threshold_no_detection(self):
        v = self.g(min_repeats=4).feed_many([1, 2] * 3)
        self.assertFalse(v.detected)

    def test_broken_cycle_no_detection(self):
        v = self.g(min_repeats=3).feed_many([1, 2, 3, 1, 2, 3, 1, 2, 99])
        self.assertFalse(v.detected)

    def test_period_above_max_not_detected(self):
        v = self.g(max_period=2, min_repeats=3).feed_many([1, 2, 3] * 5)
        self.assertFalse(v.detected)

    def test_feed_many_early_exit(self):
        g = self.g(min_repeats=2)
        v = g.feed_many([5, 5] + list(range(100, 200)))
        self.assertTrue(v.detected)
        self.assertEqual(g.stats()["fed"], 2)  # rest never fed

    def test_invalid_token_no_mutation(self):
        g = self.g()
        g.feed_many([1, 2, 3])
        before = g.stats()
        for bad in (-1, True, 1.5, "x", None):
            with self.assertRaises(ValueError):
                g.feed(bad)
        with self.assertRaises(ValueError):
            g.feed_many([4, -1])  # validated upfront, 4 not fed
        self.assertEqual(g.stats(), before)

    def test_max_token_id_bound(self):
        g = self.g(max_token_id=10)
        g.feed(10)
        with self.assertRaises(ValueError):
            g.feed(11)

    def test_random_stream_no_false_positive(self):
        rng = random.Random(42)
        v = self.g().feed_many([rng.randrange(50_000) for _ in range(20_000)])
        self.assertFalse(v.detected)

    def test_tail_bounded(self):
        g = self.g(max_period=8, min_repeats=3)
        rng = random.Random(1)
        g.feed_many([rng.randrange(10**6) for _ in range(5_000)])
        self.assertLessEqual(g.stats()["tail_len"], 8 * 4)

    def test_reset(self):
        g = self.g(min_repeats=2)
        g.feed_many([5, 5])
        g.reset()
        self.assertEqual(g.stats()["fed"], 0)
        self.assertFalse(g.feed(5).detected)

    def test_repeats_counted_beyond_threshold(self):
        g = self.g(min_repeats=2)
        for _ in range(6):
            v = g.feed(3)
        self.assertEqual(v.repeats, 6)


if __name__ == "__main__":
    unittest.main()
