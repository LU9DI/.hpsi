"""DNM P0/P1: residencia, scheduler, lote remoto, integridade."""
import hashlib
import unittest

from hpsi.memory.dnm import (
    CostBudget, Decision, ExpertBlock, IntegrityError, RemoteBatchExecutor,
    RemoteRequest, ResidencyManager, Scheduler, Tier, verify_block,
)

MB = 1 << 20


def blk(eid, size=MB, essential=False, data=None):
    sha = hashlib.sha256(data).hexdigest() if data is not None else ""
    return ExpertBlock(eid, size, sha256=sha, essential=essential)


class ResidencyTest(unittest.TestCase):
    def setUp(self):
        self.now = [1000.0]
        self.rm = ResidencyManager(
            {Tier.L1_LOCAL: 2 * MB, Tier.L2_REMOTE_GPU: 8 * MB,
             Tier.L3_COLD_STORAGE: 64 * MB},
            cooldown_s=30.0, clock=lambda: self.now[0])

    def test_budget_and_eviction_never_exceeds(self):
        self.assertTrue(self.rm.place(blk("a"), Tier.L1_LOCAL))
        self.assertTrue(self.rm.place(blk("b"), Tier.L1_LOCAL))
        self.now[0] += 100
        self.rm.record_access(["a"] * 5)
        self.assertTrue(self.rm.place(blk("c"), Tier.L1_LOCAL))
        self.assertLessEqual(self.rm.resident_bytes(Tier.L1_LOCAL), 2 * MB)
        self.assertEqual(self.rm.tier_of("a"), Tier.L1_LOCAL)  # quente fica
        self.assertIsNone(self.rm.tier_of("b"))                # frio sai

    def test_essential_never_evicted_and_oversized_rejected(self):
        self.assertTrue(self.rm.place(blk("core", essential=True),
                                      Tier.L1_LOCAL))
        self.assertTrue(self.rm.place(blk("x"), Tier.L1_LOCAL))
        self.now[0] += 100
        self.assertTrue(self.rm.place(blk("y"), Tier.L1_LOCAL))
        self.assertEqual(self.rm.tier_of("core"), Tier.L1_LOCAL)
        self.assertFalse(self.rm.place(blk("huge", 3 * MB), Tier.L1_LOCAL))
        self.assertIsNone(self.rm.tier_of("huge"))

    def test_anti_thrashing_cooldown(self):
        self.assertTrue(self.rm.place(blk("a"), Tier.L3_COLD_STORAGE))
        self.assertFalse(self.rm.place(blk("a"), Tier.L1_LOCAL))
        self.assertEqual(self.rm.thrash_blocked, 1)
        self.now[0] += 31
        self.assertTrue(self.rm.place(blk("a"), Tier.L1_LOCAL))

    def test_promote_hot_and_cooccurrence(self):
        self.rm.place(blk("a"), Tier.L3_COLD_STORAGE)
        self.rm.place(blk("b"), Tier.L3_COLD_STORAGE)
        for _ in range(4):
            self.rm.record_access(["a", "b"])
        self.assertEqual(self.rm.cooccurring("a"), ["b"])
        moved = self.rm.promote_hot(min_accesses=3)
        self.assertEqual(sorted(moved), ["a", "b"])
        self.assertEqual(self.rm.tier_of("a"), Tier.L2_REMOTE_GPU)


class SchedulerTest(unittest.TestCase):
    def setUp(self):
        self.rm = ResidencyManager({Tier.L1_LOCAL: MB,
                                    Tier.L2_REMOTE_GPU: 8 * MB})
        self.rm.place(blk("local"), Tier.L1_LOCAL)
        self.rm.place(blk("hot"), Tier.L2_REMOTE_GPU)
        self.sch = Scheduler(self.rm)

    def test_never_remote_per_isolated_token(self):
        self.assertEqual(self.sch.decide("hot", batch_tokens=1),
                         Decision.QUEUE_FOR_BATCH)
        self.assertEqual(self.sch.decide("hot", batch_tokens=16),
                         Decision.REMOTE_BATCH)
        self.assertEqual(self.sch.decide("hot", batch_tokens=1,
                                         sessions_sharing=4),
                         Decision.REMOTE_BATCH)

    def test_local_offline_and_cost_budget(self):
        self.assertEqual(self.sch.decide("local", batch_tokens=1),
                         Decision.LOCAL)
        self.sch.online = False
        self.assertEqual(self.sch.decide("hot", batch_tokens=16),
                         Decision.FALLBACK_LOCAL)
        self.sch.online = True
        self.sch.budget = CostBudget(max_cost_per_token=0.001,
                                     remote_cost_per_call=1.0)
        self.assertEqual(self.sch.decide("hot", batch_tokens=16),
                         Decision.FALLBACK_LOCAL)

    def test_prefetch_only_with_confidence_and_benefit(self):
        plan = self.sch.prefetch_plan(
            [("hot", 0.9), ("cold", 0.2), ("local", 0.99), ("mid", 0.55)],
            saved_ms=40.0, cost_ms=10.0)
        self.assertEqual([p[0] for p in plan], ["hot", "mid"])


class RemoteBatchTest(unittest.TestCase):
    def test_groups_sessions_by_expert_one_call_each(self):
        calls = []

        def transport(expert_id, payloads):
            calls.append((expert_id, len(payloads)))
            return [p.upper() for p in payloads]

        ex = RemoteBatchExecutor(transport)
        reqs = [RemoteRequest(f"s{i}", "expA", b"tok", tokens=8)
                for i in range(4)]
        reqs.append(RemoteRequest("s0", "expB", b"tok", tokens=8))
        r = ex.execute(reqs)
        self.assertEqual(sorted(calls), [("expA", 4), ("expB", 1)])
        self.assertEqual(r.calls, 2)
        self.assertEqual(r.tokens, 40)
        self.assertGreater(r.tokens_per_s, 0)
        self.assertEqual(ex.telemetry()["tokens_per_call"], 20.0)

    def test_fallback_local_on_transport_failure(self):
        def boom(expert_id, payloads):
            raise ConnectionError("rede caiu")

        ex = RemoteBatchExecutor(
            boom, local_fallback=lambda eid, p: b"local:" + p)
        r = ex.execute([RemoteRequest("s0", "expA", b"x", tokens=4)])
        self.assertEqual(r.outputs[("s0", "expA")], b"local:x")
        self.assertEqual(r.fallbacks, 1)

    def test_integrity_fail_closed(self):
        data = b"pesos"
        good = blk("a", len(data), data=data)
        self.assertEqual(verify_block(good, data), data)
        with self.assertRaises(IntegrityError):
            verify_block(good, b"pesoX")
        with self.assertRaises(IntegrityError):
            verify_block(good, b"curto")
        ex = RemoteBatchExecutor(lambda eid, ps: [b"adulterado" for _ in ps])
        req = RemoteRequest("s0", "expA", b"x",
                            expected_sha256=hashlib.sha256(b"certo").hexdigest())
        with self.assertRaises(IntegrityError):
            ex.execute([req])

    def test_empty_batch_and_bad_tokens_rejected(self):
        ex = RemoteBatchExecutor(lambda eid, ps: ps)
        with self.assertRaises(ValueError):
            ex.execute([])
        with self.assertRaises(ValueError):
            ex.execute([RemoteRequest("s", "e", b"x", tokens=0)])


if __name__ == "__main__":
    unittest.main()
