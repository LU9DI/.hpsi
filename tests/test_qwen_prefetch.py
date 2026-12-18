import threading
import unittest

from hpsi.qwen_prefetch import LayerPrefetcher


class TestLayerPrefetcher(unittest.TestCase):
    def test_order_values_and_stats(self):
        fetched = []
        def provider(i):
            fetched.append(i)
            return f"w{i}"
        with LayerPrefetcher(provider, 5, 100, max_resident_bytes=200) as pf:
            got = list(pf)
        self.assertEqual(got, [(i, f"w{i}") for i in range(5)])
        self.assertEqual(fetched, list(range(5)))
        s = pf.stats
        self.assertEqual((s.layers_yielded, s.fetches_started), (5, 5))
        self.assertEqual(s.overlapped_fetches, 4)  # all but the first
        self.assertEqual(s.peak_resident_layers, 2)
        self.assertEqual(s.peak_resident_bytes, 200)

    def test_next_fetch_starts_while_caller_holds_current(self):
        started = {i: threading.Event() for i in range(3)}
        release = threading.Event()
        def provider(i):
            started[i].set()
            if i == 1:
                release.wait(timeout=5)
            return i
        pf = LayerPrefetcher(provider, 3, 10, max_resident_bytes=20)
        idx, _ = next(pf)
        self.assertEqual(idx, 0)
        # Layer 1 fetch must begin before caller asks for it.
        self.assertTrue(started[1].wait(timeout=5))
        release.set()
        self.assertEqual([i for i, _ in pf], [1, 2])
        pf.close()

    def test_fetches_never_concurrent(self):
        lock = threading.Lock()
        active = peak = 0
        def provider(i):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            threading.Event().wait(0.01)
            with lock:
                active -= 1
            return i
        with LayerPrefetcher(provider, 6, 10, max_resident_bytes=30,
                             lookahead=2) as pf:
            self.assertEqual([i for i, _ in pf], list(range(6)))
        self.assertEqual(peak, 1)
        self.assertEqual(pf.stats.peak_resident_layers, 3)

    def test_budget_fitting_one_layer_degrades_to_serial(self):
        events = []
        def provider(i):
            events.append(("fetch", i))
            return i
        pf = LayerPrefetcher(provider, 3, 100, max_resident_bytes=150)
        idx, _ = next(pf)
        events.append(("held", idx))
        # No prefetch of layer 1 while layer 0 is held: would be 200 > 150.
        self.assertNotIn(("fetch", 1), events)
        rest = [i for i, _ in pf]
        pf.close()
        self.assertEqual(rest, [1, 2])
        self.assertEqual(pf.stats.peak_resident_bytes, 100)
        self.assertEqual(pf.stats.overlapped_fetches, 0)

    def test_oversized_layer_refused_before_any_fetch(self):
        calls = []
        with self.assertRaises(ValueError):
            LayerPrefetcher(lambda i: calls.append(i), 3, [10, 500, 10],
                            max_resident_bytes=100)
        self.assertEqual(calls, [])

    def test_validation_fail_closed(self):
        ok = lambda i: i  # noqa: E731
        bad = [
            (dict(provider=None, num_layers=1, layer_bytes=1), 10),
            (dict(provider=ok, num_layers=-1, layer_bytes=1), 10),
            (dict(provider=ok, num_layers=True, layer_bytes=1), 10),
            (dict(provider=ok, num_layers=2, layer_bytes=[1]), 10),
            (dict(provider=ok, num_layers=2, layer_bytes=[1, 0]), 10),
            (dict(provider=ok, num_layers=1, layer_bytes=1), 0),
            (dict(provider=ok, num_layers=1, layer_bytes=1), True),
        ]
        for kwargs, budget in bad:
            with self.assertRaises(ValueError, msg=str(kwargs)):
                LayerPrefetcher(max_resident_bytes=budget, **kwargs)
        for lookahead in (0, -1, 9, True):
            with self.assertRaises(ValueError):
                LayerPrefetcher(ok, 1, 1, max_resident_bytes=10,
                                lookahead=lookahead)

    def test_provider_error_surfaces_at_its_layer_only(self):
        fetched = []
        def provider(i):
            fetched.append(i)
            if i == 2:
                raise RuntimeError("disk gone")
            return i
        pf = LayerPrefetcher(provider, 5, 10, max_resident_bytes=20)
        self.assertEqual(next(pf)[0], 0)
        self.assertEqual(next(pf)[0], 1)
        with self.assertRaises(RuntimeError):
            next(pf)
        self.assertNotIn(3, fetched)  # nothing submitted past the error
        with self.assertRaises(StopIteration):
            next(pf)
        pf.close()

    def test_none_weights_refused(self):
        pf = LayerPrefetcher(lambda i: None, 2, 10, max_resident_bytes=20)
        with self.assertRaises(ValueError):
            next(pf)
        pf.close()

    def test_close_cancels_and_submits_nothing_more(self):
        fetched = []
        gate = threading.Event()
        started1 = threading.Event()
        done = threading.Event()
        def provider(i):
            fetched.append(i)
            if i == 1:
                started1.set()
                gate.wait(timeout=5)
                done.set()
            return i
        pf = LayerPrefetcher(provider, 5, 10, max_resident_bytes=20)
        self.assertEqual(next(pf)[0], 0)
        self.assertTrue(started1.wait(timeout=5))  # fetch 1 running
        pf.close()
        pf.close()  # idempotent
        gate.set()
        self.assertTrue(done.wait(timeout=5))
        self.assertEqual(fetched, [0, 1])  # layers 2+ never fetched
        with self.assertRaises(StopIteration):
            next(pf)

    def test_empty_and_per_layer_sizes_callable(self):
        with LayerPrefetcher(lambda i: i, 0, 10,
                             max_resident_bytes=10) as pf:
            self.assertEqual(list(pf), [])
        with LayerPrefetcher(lambda i: i, 3, lambda i: 10 * (i + 1),
                             max_resident_bytes=50) as pf:
            self.assertEqual([i for i, _ in pf], [0, 1, 2])
        self.assertLessEqual(pf.stats.peak_resident_bytes, 50)


if __name__ == "__main__":
    unittest.main()
