import math
import unittest

from hpsi.cacheblend_reuse import (
    CacheBlendError, plan_reuse, validate_plan_entry,
)

CHUNKS = [
    {"chunk_id": "rag-a", "deviations": [0.1, 0.9, 0.2, 0.8]},
    {"chunk_id": "rag-b", "deviations": [0.3, 0.4, 0.05, 0.6]},
]


def plan(**kw):
    kw.setdefault("enabled", True)
    return plan_reuse(CHUNKS, kw.pop("fraction", 0.25), **kw)


class TestPlan(unittest.TestCase):
    def test_global_hkvd_selection(self):
        p = plan()  # k=2: deviations 0.9 (a,1) and 0.8 (a,3), both in a
        self.assertEqual(p["recompute_tokens"], 2)
        self.assertEqual(p["chunks"][0]["recompute_indices"], [1, 3])
        self.assertEqual(p["chunks"][1]["recompute_indices"], [])
        self.assertEqual(p["reused_tokens"], 6)
        self.assertAlmostEqual(p["reuse_ratio"], 0.75)
        self.assertAlmostEqual(p["max_reused_deviation"], 0.6)
        self.assertFalse(p["quality_claim"])
        self.assertEqual(p["downloaded_bytes"], 0)

    def test_ceil_and_full_recompute(self):
        self.assertEqual(plan(fraction=0.01)["recompute_tokens"], 1)
        p = plan(fraction=1.0)
        self.assertEqual(p["reused_tokens"], 0)
        self.assertEqual(p["mean_reused_deviation"], 0.0)

    def test_zero_fraction_flags_risk(self):
        p = plan(fraction=0.0)
        self.assertEqual(p["recompute_tokens"], 0)
        self.assertTrue(p["no_recompute_risk"])

    def test_deterministic_ties(self):
        chunks = [{"chunk_id": "x", "deviations": [0.5, 0.5]},
                  {"chunk_id": "y", "deviations": [0.5, 0.5]}]
        p = plan_reuse(chunks, 0.5, enabled=True)
        self.assertEqual(p["chunks"][0]["recompute_indices"], [0, 1])
        self.assertEqual(p["chunks"][1]["recompute_indices"], [])

    def test_kv_bytes(self):
        self.assertEqual(plan(kv_bytes_per_token=1024)["reused_kv_bytes"], 6144)

    def test_opt_in_strict(self):
        for bad in (False, 1, "yes", None):
            with self.assertRaises(CacheBlendError):
                plan_reuse(CHUNKS, 0.25, enabled=bad)

    def test_fail_closed_inputs(self):
        bad_calls = [
            ([], 0.25),
            ([{"chunk_id": "a", "deviations": []}], 0.25),
            ([{"chunk_id": "a", "deviations": [float("nan")]}], 0.25),
            ([{"chunk_id": "a", "deviations": [float("inf")]}], 0.25),
            ([{"chunk_id": "a", "deviations": [-0.1]}], 0.25),
            ([{"chunk_id": "a", "deviations": [True]}], 0.25),
            ([{"chunk_id": "a", "deviations": [0.1]},
              {"chunk_id": "a", "deviations": [0.2]}], 0.25),
            ([{"chunk_id": "a", "deviations": [0.1], "extra": 1}], 0.25),
            ([{"chunk_id": "", "deviations": [0.1]}], 0.25),
            (CHUNKS, -0.1), (CHUNKS, 1.1), (CHUNKS, float("nan")),
            (CHUNKS, True),
            ([{"chunk_id": "a", "deviations": [0.0] * 4097}], 0.25),
            ([{"chunk_id": str(i), "deviations": [0.0]} for i in range(65)], 0.25),
        ]
        for chunks, frac in bad_calls:
            with self.assertRaises(CacheBlendError, msg=str((chunks, frac))[:60]):
                plan_reuse(chunks, frac, enabled=True)
        with self.assertRaises(CacheBlendError):
            plan(kv_bytes_per_token=0)
        with self.assertRaises(CacheBlendError):
            plan(kv_bytes_per_token=True)


class TestEntry(unittest.TestCase):
    def entry(self):
        p = plan()
        return {k: p[k] for k in (
            "kind", "shadow", "quality_claim", "downloaded_bytes",
            "total_tokens", "recompute_tokens", "reused_tokens", "reuse_ratio")}

    def test_roundtrip(self):
        e = self.entry()
        self.assertEqual(validate_plan_entry(e, enabled=True), e)

    def test_corrupted_entries_rejected(self):
        for mutate in (
            lambda e: e.update(kind="other"),
            lambda e: e.update(shadow=False),
            lambda e: e.update(quality_claim=True),
            lambda e: e.update(downloaded_bytes=1),
            lambda e: e.update(reused_tokens=5),
            lambda e: e.update(reuse_ratio=0.5),
            lambda e: e.update(extra=1),
            lambda e: e.pop("kind"),
        ):
            e = self.entry()
            mutate(e)
            with self.assertRaises(CacheBlendError):
                validate_plan_entry(e, enabled=True)
        with self.assertRaises(CacheBlendError):
            validate_plan_entry(self.entry())  # not enabled


if __name__ == "__main__":
    unittest.main()
