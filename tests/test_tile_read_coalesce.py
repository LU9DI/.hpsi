import random
import unittest

from hpsi.tile_read_coalesce import (
    TileReadError, TileRequest, execute_plan, plan_tile_reads)

ON = dict(enabled=True)


def blob(n, seed=7):
    rng = random.Random(seed)
    return bytes(rng.randrange(256) for _ in range(n))


class TestPlan(unittest.TestCase):
    def test_shuffled_within_barrier_sorted_and_merged(self):
        reqs = [TileRequest(f"t{i}", i * 100, 100) for i in (2, 0, 3, 1)]
        p = plan_tile_reads(reqs, max_buffer_bytes=1000, **ON)
        self.assertEqual(p.planned_reads, 1)
        self.assertEqual(p.planned_seeks, 1)
        self.assertGreater(p.naive_seeks, 1)
        self.assertEqual(p.gap_bytes_wasted, 0)
        self.assertEqual(p.bytes_read, p.bytes_requested)

    def test_gap_threshold_and_waste_accounted(self):
        reqs = [TileRequest("a", 0, 100), TileRequest("b", 150, 100)]
        p = plan_tile_reads(reqs, max_gap_bytes=49, **ON)
        self.assertEqual(p.planned_reads, 2)
        p = plan_tile_reads(reqs, max_gap_bytes=50, **ON)
        self.assertEqual(p.planned_reads, 1)
        self.assertEqual(p.gap_bytes_wasted, 50)
        self.assertEqual(p.bytes_read, 250)

    def test_buffer_bound_never_exceeded_and_oversized_chunked(self):
        reqs = [TileRequest(f"t{i}", i * 100, 100) for i in range(10)]
        reqs.append(TileRequest("big", 1000, 950))
        p = plan_tile_reads(reqs, max_buffer_bytes=300, **ON)
        self.assertLessEqual(p.max_buffer_used, 300)
        data = blob(1950)
        out = execute_plan(p, lambda o, n: data[o:o + n], **ON)
        for r in reqs:
            self.assertEqual(out[r.tile_id], data[r.offset:r.offset + r.length])

    def test_barrier_never_crossed(self):
        # b (barrier 1) sits between a and c (barrier 0) in the file;
        # merging a..c would read b early across the barrier: forbidden.
        reqs = [TileRequest("a", 0, 100, 0), TileRequest("b", 100, 100, 1),
                TileRequest("c", 200, 100, 0)]
        p = plan_tile_reads(reqs, max_buffer_bytes=1000, **ON)
        for rd in p.reads:
            self.assertEqual(len({s.tile_id for s in rd.segments}),
                             len(rd.segments))
            barriers = {r.barrier for r in reqs
                        if r.tile_id in {s.tile_id for s in rd.segments}}
            self.assertEqual(len(barriers), 1)
        # barrier 0 reads come before barrier 1 reads
        self.assertEqual([rd.barrier for rd in p.reads],
                         sorted(rd.barrier for rd in p.reads))

    def test_exact_bytes_random_layout(self):
        rng = random.Random(42)
        reqs, off = [], 0
        for i in range(60):
            off += rng.choice((0, 0, 17, 300))
            ln = rng.choice((1, 64, 500, 2000))
            reqs.append(TileRequest(f"t{i}", off, ln, i // 20))
            off += ln
        data = blob(off, seed=3)
        shuffled = reqs[:]
        rng.shuffle(shuffled)
        p = plan_tile_reads(shuffled, max_gap_bytes=512,
                            max_buffer_bytes=4096, **ON)
        out = execute_plan(p, lambda o, n: data[o:o + n], **ON)
        for r in reqs:
            self.assertEqual(out[r.tile_id],
                             data[r.offset:r.offset + r.length])
        self.assertLessEqual(p.planned_seeks, p.naive_seeks)
        self.assertEqual(p.gap_bytes_wasted,
                         p.bytes_read - p.bytes_requested)

    def test_first_tile_delay_reported(self):
        # first-requested tile is last in file order: delay must show up
        reqs = [TileRequest("last", 900, 100), TileRequest("a", 0, 100),
                TileRequest("b", 100, 100)]
        p = plan_tile_reads(reqs, max_buffer_bytes=150, **ON)
        self.assertGreater(p.first_tile_bytes_before, 0)
        self.assertGreater(p.max_displacement, 0)

    def test_cost_model_hdd_vs_nvme(self):
        reqs = [TileRequest(f"t{i}", i * 1000, 1000)
                for i in (5, 1, 9, 0, 3, 7, 2, 8, 4, 6)]
        p = plan_tile_reads(reqs, max_buffer_bytes=100000, **ON)
        naive, planned = p.estimated_seconds(0.008, 120e6)   # HDD-ish
        self.assertLess(planned, naive)
        with self.assertRaises(TileReadError):
            p.estimated_seconds(0, 120e6)
        with self.assertRaises(TileReadError):
            p.estimated_seconds(0.008, float("inf"))


class TestFailClosed(unittest.TestCase):
    def test_opt_in_strict(self):
        reqs = [TileRequest("a", 0, 10)]
        for kw in ({}, dict(enabled=False), dict(enabled=1),
                   dict(enabled="yes")):
            with self.assertRaises(TileReadError):
                plan_tile_reads(reqs, **kw)
        p = plan_tile_reads(reqs, **ON)
        with self.assertRaises(TileReadError):
            execute_plan(p, lambda o, n: b"x" * n)

    def test_bad_inputs(self):
        bad = [
            [], None, "x", [object()],
            [TileRequest("", 0, 10)],
            [TileRequest("a", 0, 10), TileRequest("a", 20, 10)],
            [TileRequest("a", -1, 10)],
            [TileRequest("a", 0, 0)],
            [TileRequest("a", 0, True)],
            [TileRequest("a", 0.5, 10)],
            [TileRequest("a", 0, 10, -1)],
            [TileRequest("a", 0, 100), TileRequest("b", 50, 100)],  # overlap
        ]
        for reqs in bad:
            with self.assertRaises(TileReadError, msg=repr(reqs)):
                plan_tile_reads(reqs, **ON)
        with self.assertRaises(TileReadError):
            plan_tile_reads([TileRequest("a", 0, 10)], max_gap_bytes=-1, **ON)
        with self.assertRaises(TileReadError):
            plan_tile_reads([TileRequest("a", 0, 10)], max_buffer_bytes=0, **ON)

    def test_short_read_no_partial(self):
        reqs = [TileRequest("a", 0, 100), TileRequest("b", 100, 100)]
        p = plan_tile_reads(reqs, max_buffer_bytes=100, **ON)
        calls = []

        def flaky(o, n):
            calls.append(o)
            return b"x" * n if len(calls) == 1 else b"x" * (n - 1)

        with self.assertRaises(TileReadError):
            execute_plan(p, flaky, **ON)
        with self.assertRaises(TileReadError):
            execute_plan(p, lambda o, n: "not-bytes", **ON)
        with self.assertRaises(TileReadError):
            execute_plan("not-a-plan", lambda o, n: b"", **ON)


if __name__ == "__main__":
    unittest.main()
