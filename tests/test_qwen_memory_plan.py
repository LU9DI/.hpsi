"""Memory planner: exact arithmetic, fail-closed, budget solver."""

import unittest
from types import SimpleNamespace

from hpsi.qwen_adapter import QwenConfig, layer_bytes_bf16
from hpsi.qwen_kv_quant import quantized_kv_bytes
from hpsi.qwen_memory_plan import (kv_bytes, layer_weight_bytes,
                                   max_seq_for_budget, plan_memory)

CFG = QwenConfig()  # real Qwen2.5-7B geometry, arithmetic only


class TestMemoryPlan(unittest.TestCase):
    def test_layer_bytes_match_adapter(self):
        self.assertEqual(layer_weight_bytes(CFG), layer_bytes_bf16(CFG))

    def test_kv_int8_matches_queued_quant_slice(self):
        self.assertEqual(
            kv_bytes(CFG, 4096, mode="int8"),
            quantized_kv_bytes(CFG, 4096, layers=CFG.num_hidden_layers))

    def test_kv_float32_formula(self):
        expect = 28 * 8192 * 2 * 4 * 128 * 4
        self.assertEqual(kv_bytes(CFG, 8192), expect)

    def test_peak_is_component_sum_and_dense_zero(self):
        plan = plan_memory(CFG, 8192, kv_mode="int8")
        self.assertEqual(plan.peak_bytes,
                         sum(s for _, s in plan.components))
        self.assertEqual(plan.dense_scores_bytes_materialized, 0)
        self.assertEqual(plan.downloaded_bytes, 0)
        self.assertEqual(plan.largest()[0],
                         "resident_layer_weights_bf16")

    def test_int8_kv_smaller_than_float32(self):
        self.assertLess(plan_memory(CFG, 32768, kv_mode="int8").peak_bytes,
                        plan_memory(CFG, 32768).peak_bytes)

    def test_require_fits_fail_closed_with_overage(self):
        plan = plan_memory(CFG, 8192)
        plan.require_fits(plan.peak_bytes)
        with self.assertRaisesRegex(ValueError, "exceeds budget"):
            plan.require_fits(plan.peak_bytes - 1)

    def test_max_seq_solver_is_maximal(self):
        budget = 2 * 1024**3
        seq = max_seq_for_budget(CFG, budget, kv_mode="int8")
        self.assertGreater(seq, 0)
        self.assertTrue(plan_memory(CFG, seq, kv_mode="int8")
                        .fits(budget))
        self.assertFalse(plan_memory(CFG, seq + 1, kv_mode="int8")
                         .fits(budget))

    def test_max_seq_zero_when_fixed_cost_exceeds_budget(self):
        self.assertEqual(max_seq_for_budget(CFG, 1024), 0)

    def test_resident_layers_scale_and_bound(self):
        one = plan_memory(CFG, 128).component(
            "resident_layer_weights_bf16")
        two = plan_memory(CFG, 128, resident_layers=2).component(
            "resident_layer_weights_bf16")
        self.assertEqual(two, 2 * one)
        with self.assertRaises(ValueError):
            plan_memory(CFG, 128, resident_layers=29)

    def test_invalid_inputs_fail_closed(self):
        for kwargs in ({"seq_len": 0}, {"seq_len": True},
                       {"kv_mode": "int4"}, {"prefill_chunk": 0},
                       {"embed_cache_bytes": -1},
                       {"lm_head_tile_rows": CFG.vocab_size + 1}):
            seq = kwargs.pop("seq_len", 128)
            with self.assertRaises(ValueError, msg=str(kwargs)):
                plan_memory(CFG, seq, **kwargs)
        bad = SimpleNamespace(hidden_size=100, intermediate_size=10,
                              num_hidden_layers=1, num_attention_heads=3,
                              num_key_value_heads=1, vocab_size=10)
        with self.assertRaises(ValueError):
            plan_memory(bad, 8)
        with self.assertRaises(ValueError):
            plan_memory(CFG, 8).fits(0)


if __name__ == "__main__":
    unittest.main()
