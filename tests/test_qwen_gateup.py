"""Gate/up fusion regression: equivalence, bounds, fallback, evidence.

Synthetic only -- no weights downloaded, no real-model claim.
Gate pre-declared in hpsi.qwen_gateup (max_abs_err<=1e-5, named
intermediate reduction>=4x on the evidence shape, dense=0).
"""

import unittest

import numpy as np

from hpsi.qwen_adapter import QwenConfig, forward_layer
from hpsi.qwen_gateup import (
    GateUpStats,
    build_gateup_evidence,
    forward_layer_fused,
    swiglu_gateup_fused,
    swiglu_reference,
)
from tests.test_qwen_adapter import SMALL, make_weights


def synth(seq=5, hidden=16, inter=40, seed=11, scale=0.2):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((seq, hidden)).astype(np.float32)
    gate = (rng.standard_normal((inter, hidden)) * scale).astype(np.float32)
    up = (rng.standard_normal((inter, hidden)) * scale).astype(np.float32)
    down = (rng.standard_normal((hidden, inter)) * scale).astype(np.float32)
    return x, gate, up, down


class TestGateUpFusion(unittest.TestCase):
    def test_equivalence_block_sizes_incl_nondivisible(self):
        x, gate, up, down = synth()
        ref = swiglu_reference(x, gate, up, down)
        for block in (1, 7, 16, 40, 512):
            out = swiglu_gateup_fused(x, gate, up, down, block_size=block)
            np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-6)

    def test_peak_intermediate_bounded_dense_zero(self):
        x, gate, up, down = synth(seq=8, hidden=64, inter=256)
        stats = GateUpStats()
        swiglu_gateup_fused(x, gate, up, down, block_size=32, stats=stats)
        self.assertEqual(stats.blocks, 8)
        self.assertEqual(stats.peak_intermediate_bytes, 2 * 8 * 32 * 4)
        self.assertEqual(stats.full_intermediate_bytes, 2 * 8 * 256 * 4)
        self.assertEqual(stats.dense_weight_bytes_materialized, 0)
        self.assertFalse(stats.fallback_used)

    def test_large_gate_values_stable(self):
        x, gate, up, down = synth(scale=50.0)
        out = swiglu_gateup_fused(x, gate, up, down, block_size=8)
        self.assertTrue(np.all(np.isfinite(out)))
        np.testing.assert_allclose(
            out, swiglu_reference(x, gate, up, down), rtol=1e-4, atol=1e-3
        )

    def test_fallback_non_float32_disclosed(self):
        x, gate, up, down = (a.astype(np.float64) for a in synth())
        stats = GateUpStats()
        out = swiglu_gateup_fused(x, gate, up, down, block_size=8, stats=stats)
        self.assertTrue(stats.fallback_used)
        np.testing.assert_allclose(
            out, swiglu_reference(x, gate, up, down), rtol=1e-5, atol=1e-6
        )

    def test_fail_closed(self):
        x, gate, up, down = synth()
        for kwargs in ({"block_size": 0}, {"block_size": -1}, {"block_size": 1.5}):
            with self.assertRaises(ValueError):
                swiglu_gateup_fused(x, gate, up, down, **kwargs)
        with self.assertRaises(ValueError):  # up shape mismatch
            swiglu_gateup_fused(x, gate, up[:-1], down)
        with self.assertRaises(ValueError):  # down shape mismatch
            swiglu_gateup_fused(x, gate, up, down[:, :-1])
        bad = x.copy(); bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            swiglu_gateup_fused(bad, gate, up, down)

    def test_forward_layer_fused_matches_reference_layer(self):
        rng = np.random.default_rng(3)
        x = rng.standard_normal((6, SMALL.hidden_size)).astype(np.float32)
        w = make_weights()
        stats = GateUpStats()
        out = forward_layer_fused(x, w, SMALL, block_size=16, stats=stats)
        np.testing.assert_allclose(out, forward_layer(x, w, SMALL), rtol=1e-5, atol=1e-6)
        self.assertLess(stats.peak_intermediate_bytes, stats.full_intermediate_bytes)
        self.assertEqual(stats.dense_weight_bytes_materialized, 0)

    def test_evidence_manifest_gate_and_reproducible_hashes(self):
        ev = build_gateup_evidence()
        self.assertEqual(ev["gate"]["verdict"], "PASSOU")
        self.assertLessEqual(ev["max_abs_err"], 1e-5)
        self.assertGreaterEqual(ev["intermediate_reduction_x"], 4.0)
        self.assertEqual(ev["dense_weight_bytes_materialized"], 0)
        self.assertEqual(ev["downloaded_bytes"], 0)
        self.assertEqual(ev["final_go"], "BLOCKED")
        again = build_gateup_evidence()
        self.assertEqual(ev["sha256"], again["sha256"])
        self.assertEqual(ev["max_abs_err"], again["max_abs_err"])


if __name__ == "__main__":
    unittest.main()
