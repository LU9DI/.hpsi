"""GPT-NeoX (Pythia) and Llama-style adapters onto one runtime."""
import unittest

from hpsi.memory.arch_adapters import (adapt_config, detect_arch,
                                       expected_shapes, map_tensor_names,
                                       runtime_plan, split_neox_qkv,
                                       validate_shapes)

# Pythia-410m-shaped config (real dimensions, config only).
NEOX_CONFIG = {
    "architectures": ["GPTNeoXForCausalLM"], "model_type": "gpt_neox",
    "hidden_size": 1024, "num_hidden_layers": 24,
    "num_attention_heads": 16, "intermediate_size": 4096,
    "vocab_size": 50304, "max_position_embeddings": 2048,
    "rotary_emb_base": 10000, "layer_norm_eps": 1e-5,
    "use_parallel_residual": True,
}
# Llama-3-8B-shaped config (real dimensions, config only).
LLAMA_CONFIG = {
    "architectures": ["LlamaForCausalLM"], "model_type": "llama",
    "hidden_size": 4096, "num_hidden_layers": 32,
    "num_attention_heads": 32, "num_key_value_heads": 8,
    "intermediate_size": 14336, "vocab_size": 128256,
    "max_position_embeddings": 8192, "rope_theta": 500000.0,
    "rms_norm_eps": 1e-5,
}
SMALL_NEox = {**NEOX_CONFIG, "hidden_size": 64, "num_hidden_layers": 2,
              "num_attention_heads": 4, "intermediate_size": 256,
              "vocab_size": 1000}
SMALL_LLAMA = {**LLAMA_CONFIG, "hidden_size": 64, "num_hidden_layers": 2,
               "num_attention_heads": 4, "num_key_value_heads": 2,
               "intermediate_size": 176, "vocab_size": 1000}


def neox_names(layers=2):
    names = ["gpt_neox.embed_in.weight", "gpt_neox.final_layer_norm.weight",
             "gpt_neox.final_layer_norm.bias", "embed_out.weight",
             "embed_out.bias"]
    for i in range(layers):
        p = f"gpt_neox.layers.{i}"
        names += [f"{p}.input_layernorm.weight", f"{p}.input_layernorm.bias",
                  f"{p}.attention.query_key_value.weight",
                  f"{p}.attention.query_key_value.bias",
                  f"{p}.attention.dense.weight", f"{p}.attention.dense.bias",
                  f"{p}.post_attention_layernorm.weight",
                  f"{p}.post_attention_layernorm.bias",
                  f"{p}.mlp.dense_h_to_4h.weight",
                  f"{p}.mlp.dense_h_to_4h.bias",
                  f"{p}.mlp.dense_4h_to_h.weight",
                  f"{p}.mlp.dense_4h_to_h.bias"]
    return names


def llama_names(layers=2):
    names = ["model.embed_tokens.weight", "model.norm.weight",
             "lm_head.weight"]
    for i in range(layers):
        p = f"model.layers.{i}"
        names += [f"{p}.input_layernorm.weight",
                  f"{p}.self_attn.q_proj.weight",
                  f"{p}.self_attn.k_proj.weight",
                  f"{p}.self_attn.v_proj.weight",
                  f"{p}.self_attn.o_proj.weight",
                  f"{p}.post_attention_layernorm.weight",
                  f"{p}.mlp.gate_proj.weight", f"{p}.mlp.up_proj.weight",
                  f"{p}.mlp.down_proj.weight"]
    return names


class ArchAdaptersTest(unittest.TestCase):
    def test_detect_and_adapt_real_shaped_configs(self):
        neox = adapt_config(NEOX_CONFIG)
        self.assertEqual((neox.arch, neox.head_dim, neox.kv_heads),
                         ("gpt_neox", 64, 16))
        self.assertTrue(neox.qkv_fused)
        self.assertEqual(neox.norm, "layernorm")
        self.assertEqual(neox.mlp, "dense")
        llama = adapt_config(LLAMA_CONFIG)
        self.assertEqual((llama.arch, llama.head_dim, llama.kv_heads,
                          llama.gqa_group), ("llama", 128, 8, 4))
        self.assertFalse(llama.qkv_fused)
        self.assertEqual(llama.norm, "rmsnorm")
        self.assertEqual(llama.mlp, "swiglu")
        self.assertEqual(detect_arch({"model_type": "qwen2"}), "llama")
        with self.assertRaises(ValueError):
            detect_arch({"model_type": "bert"})

    def test_neox_tensor_mapping_total(self):
        mapped, unmapped = map_tensor_names(neox_names(), "gpt_neox")
        self.assertEqual(unmapped, [])
        self.assertEqual(mapped["embed"], "gpt_neox.embed_in.weight")
        self.assertEqual(mapped["layers.1.attn.qkv.weight"],
                         "gpt_neox.layers.1.attention.query_key_value.weight")
        self.assertEqual(mapped["layers.0.mlp.in.weight"],
                         "gpt_neox.layers.0.mlp.dense_h_to_4h.weight")
        self.assertEqual(mapped["lm_head.weight"], "embed_out.weight")

    def test_llama_tensor_mapping_total_and_unmapped_reported(self):
        names = llama_names() + ["model.layers.0.self_attn.rotary_emb.inv_freq",
                                 "unknown.tensor"]
        mapped, unmapped = map_tensor_names(names, "llama")
        self.assertEqual(mapped["layers.1.attn.k.weight"],
                         "model.layers.1.self_attn.k_proj.weight")
        self.assertEqual(mapped["layers.0.mlp.gate.weight"],
                         "model.layers.0.mlp.gate_proj.weight")
        self.assertEqual(sorted(unmapped),
                         ["model.layers.0.self_attn.rotary_emb.inv_freq",
                          "unknown.tensor"])

    def test_shape_validation_both_families(self):
        for config, names in ((SMALL_NEox, neox_names()),
                              (SMALL_LLAMA, llama_names())):
            cfg = adapt_config(config)
            mapped, _ = map_tensor_names(names, cfg.arch)
            shapes = {src: expected_shapes(cfg)[canon]
                      for canon, src in mapped.items()
                      if canon in expected_shapes(cfg)}
            self.assertEqual(validate_shapes(cfg, mapped, shapes), [])
            broken = dict(shapes)
            victim = mapped["layers.0.attn.o.weight"]
            broken[victim] = [1, 1]
            errors = validate_shapes(cfg, mapped, broken)
            self.assertEqual(len(errors), 1)
            self.assertIn("layers.0.attn.o.weight", errors[0])
        # GQA: k/v narrower than q in Llama, fused 3x in NeoX.
        llama = adapt_config(SMALL_LLAMA)
        self.assertEqual(expected_shapes(llama)["layers.0.attn.k.weight"],
                         [32, 64])
        neox = adapt_config(SMALL_NEox)
        self.assertEqual(expected_shapes(neox)["layers.0.attn.qkv.weight"],
                         [192, 64])

    def test_tied_embeddings_allowed_missing_others_not(self):
        cfg = adapt_config(SMALL_LLAMA)
        names = [n for n in llama_names() if n != "lm_head.weight"]
        mapped, _ = map_tensor_names(names, "llama")
        shapes = {src: expected_shapes(cfg)[canon]
                  for canon, src in mapped.items()
                  if canon in expected_shapes(cfg)}
        self.assertEqual(validate_shapes(cfg, mapped, shapes), [])
        del mapped["layers.1.mlp.down.weight"]
        errors = validate_shapes(cfg, mapped, shapes)
        self.assertEqual(errors, ["missing layers.1.mlp.down.weight"])

    def test_split_neox_qkv_deinterleaves_per_head(self):
        heads, head_dim, hidden = 2, 2, 3
        # Row r filled with value r: fused order h0q,h0k,h0v,h1q,h1k,h1v.
        flat = [float(r) for r in range(3 * heads * head_dim)
                for _ in range(hidden)]
        q, k, v = split_neox_qkv(flat, heads=heads, head_dim=head_dim,
                                 hidden=hidden)
        rows = lambda part: [part[i] for i in range(0, len(part), hidden)]
        self.assertEqual(rows(q), [0.0, 1.0, 6.0, 7.0])
        self.assertEqual(rows(k), [2.0, 3.0, 8.0, 9.0])
        self.assertEqual(rows(v), [4.0, 5.0, 10.0, 11.0])
        with self.assertRaises(ValueError):
            split_neox_qkv([0.0], heads=heads, head_dim=head_dim,
                           hidden=hidden)

    def test_runtime_plan_same_shape_both_families(self):
        plans = []
        for config, names in ((SMALL_NEox, neox_names()),
                              (SMALL_LLAMA, llama_names())):
            cfg = adapt_config(config)
            mapped, _ = map_tensor_names(names, cfg.arch)
            plan = runtime_plan(cfg, mapped)
            self.assertEqual([s["stage"] for s in plan],
                             ["embed", "layer.0", "layer.1", "head"])
            for stage in plan:
                for tensor in stage["tensors"]:
                    self.assertIn(tensor, mapped)
            plans.append(plan)
        # Same stage skeleton; only fused-vs-split/dense-vs-swiglu differ.
        self.assertIn("layers.0.attn.qkv.weight", plans[0][1]["tensors"])
        self.assertIn("layers.0.attn.q.weight", plans[1][1]["tensors"])


if __name__ == "__main__":
    unittest.main()
