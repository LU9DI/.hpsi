import random
import unittest

from hpsi.moe_expert_cache import ExpertCache, ExpertCacheError

SIZES = {(layer, e): 100 for layer in range(2) for e in range(8)}


def make(budget=400, **kw):
    return ExpertCache(SIZES, budget, enabled=True, **kw)


class TestOptInAndValidation(unittest.TestCase):
    def test_opt_in_required(self):
        with self.assertRaises(ExpertCacheError):
            ExpertCache(SIZES, 400)
        with self.assertRaises(ExpertCacheError):
            ExpertCache(SIZES, 400, enabled=1)

    def test_bad_registry(self):
        for sizes, budget in [({}, 400), ({(0, 0): 0}, 400), ({(0, 0): True}, 400),
                              ({(0,): 10}, 400), ({(-1, 0): 10}, 400),
                              (SIZES, 0), (SIZES, True)]:
            with self.assertRaises(ExpertCacheError):
                ExpertCache(sizes, budget, enabled=True)

    def test_bad_shared(self):
        with self.assertRaises(ExpertCacheError):
            make(shared=[(9, 9)])
        with self.assertRaises(ExpertCacheError):
            make(shared=[(0, 0), (0, 0)])
        with self.assertRaises(ExpertCacheError):  # shared alone over budget
            make(budget=150, shared=[(0, 0), (0, 1)])


class TestPlanning(unittest.TestCase):
    def test_loads_then_hits_and_dedupe(self):
        c = make()
        p1 = c.plan_step(0, [1, 2, 2, 1])
        self.assertEqual(p1.loads, ((0, 1), (0, 2)))
        self.assertEqual(p1.hits, ())
        self.assertEqual(p1.bytes_to_load, 200)
        p2 = c.plan_step(0, [2, 3])
        self.assertEqual(p2.hits, ((0, 2),))
        self.assertEqual(p2.loads, ((0, 3),))
        self.assertEqual(c.resident_bytes, 300)

    def test_lru_eviction_order(self):
        c = make(budget=300)
        c.plan_step(0, [0, 1, 2])
        c.plan_step(0, [0])          # touch 0 -> LRU order 1,2,0
        p = c.plan_step(0, [3])      # must evict 1 (LRU), not 0/2
        self.assertEqual(p.evictions, ((0, 1),))
        self.assertEqual(c.resident(), frozenset({(0, 0), (0, 2), (0, 3)}))

    def test_routed_never_evicted_in_same_step(self):
        c = make(budget=300)
        c.plan_step(0, [0, 1, 2])
        p = c.plan_step(0, [0, 3, 4])  # 0 routed+resident; evict 1,2
        self.assertEqual(set(p.evictions), {(0, 1), (0, 2)})
        self.assertTrue({(0, 0), (0, 3), (0, 4)} <= c.resident())
        self.assertLessEqual(c.resident_bytes, 300)

    def test_oversize_step_fails_closed_without_mutation(self):
        c = make(budget=300)
        c.plan_step(0, [0, 1])
        before_resident, before_stats = c.resident(), c.stats()
        with self.assertRaises(ExpertCacheError):
            c.plan_step(0, [2, 3, 4, 5])  # 400 > budget: refuse, never drop
        self.assertEqual(c.resident(), before_resident)
        self.assertEqual(c.stats(), before_stats)

    def test_unknown_and_invalid_step_no_mutation(self):
        c = make()
        c.plan_step(0, [0])
        before = (c.resident(), c.stats())
        for layer, ids in [(0, [99]), (9, [0]), (0, []), (0, [True]),
                           (0, "12"), (-1, [0]), (0, None)]:
            with self.assertRaises(ExpertCacheError):
                c.plan_step(layer, ids)
        self.assertEqual((c.resident(), c.stats()), before)

    def test_shared_pinned_never_evicted(self):
        c = make(budget=300, shared=[(0, 7)])
        self.assertEqual(c.resident_bytes, 100)
        p = c.plan_step(0, [7, 1])  # shared counts as hit, no load
        self.assertEqual(p.hits, ((0, 7),))
        self.assertEqual(p.loads, ((0, 1),))
        for e in range(2, 7):  # churn hard
            c.plan_step(0, [e, (e + 1) % 7])
        self.assertIn((0, 7), c.resident())
        self.assertLessEqual(c.resident_bytes, 300)

    def test_variable_sizes_and_stats(self):
        sizes = {(0, 0): 50, (0, 1): 150, (0, 2): 100}
        c = ExpertCache(sizes, 200, enabled=True)
        c.plan_step(0, [0, 1])
        p = c.plan_step(0, [2])  # evict LRU 0 then 1? 200+100>200: evict 0 (50) still 250, evict 1
        self.assertEqual(p.evictions, ((0, 0), (0, 1)))
        s = c.stats()
        self.assertEqual((s.steps, s.hits, s.misses, s.evictions), (2, 0, 3, 2))
        self.assertEqual(s.bytes_loaded, 300)
        self.assertEqual(s.peak_resident_bytes, 200)

    def test_budget_invariant_fuzz(self):
        rng = random.Random(20261218)
        sizes = {(l, e): rng.choice([64, 128, 256]) for l in range(4) for e in range(16)}
        c = ExpertCache(sizes, 2048, shared=[(0, 0)], enabled=True)
        for _ in range(3000):
            layer = rng.randrange(4)
            ids = rng.sample(range(16), rng.choice([1, 2, 4, 8]))
            try:
                plan = c.plan_step(layer, ids)
            except ExpertCacheError:
                continue  # oversize routed set: fail-closed is correct
            self.assertLessEqual(plan.resident_bytes, 2048)
            self.assertTrue({(layer, i) for i in ids} <= c.resident())
            self.assertIn((0, 0), c.resident())


class TestPolicies(unittest.TestCase):
    def test_bad_policy(self):
        with self.assertRaises(ExpertCacheError):
            make(policy="fifo")
        with self.assertRaises(ExpertCacheError):
            make(aging_interval=0)

    def test_lfu_beats_lru_under_cyclic_layer_access(self):
        # 4 layers cycling, budget holds 4 experts: LRU thrashes (each
        # layer's expert evicted before its next turn); LFU keeps hot set.
        sizes = {(l, e): 100 for l in range(4) for e in range(4)}
        results = {}
        for policy in ("lru", "lfu"):
            c = ExpertCache(sizes, 400, policy=policy, enabled=True)
            for step in range(200):
                layer = step % 4
                c.plan_step(layer, [0 if step % 8 < 6 else 1 + (step // 4) % 3])
            results[policy] = c.stats()
        self.assertGreater(results["lfu"].hits, results["lru"].hits)
        self.assertLess(results["lfu"].bytes_loaded, results["lru"].bytes_loaded)


if __name__ == "__main__":
    unittest.main()
