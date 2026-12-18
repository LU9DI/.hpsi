"""Qwen2.5-7B adapter smoke: SwiGLU/RMSNorm/GQA/RoPE + mmap streaming.

Synthetic reduced geometry only -- no weights downloaded, no quality
claim.  Real-model gates are pre-registered in
docs/decisions/2026-12-17-qwen25-7b-adapter-preregistration.md.
"""

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from hpsi.qwen_adapter import (
    QwenConfig,
    QwenLayerWeights,
    SafetensorsMmapStore,
    apply_rope,
    forward_layer,
    layer_bytes_bf16,
    layer_tensor_shapes,
    rms_norm,
    silu,
    swiglu,
)

SMALL = QwenConfig(
    hidden_size=64, intermediate_size=128, num_hidden_layers=1,
    num_attention_heads=4, num_key_value_heads=2, vocab_size=256,
)


def make_weights(cfg=SMALL, seed=7):
    rng = np.random.default_rng(seed)
    shapes = layer_tensor_shapes(cfg, 0)
    arr = {
        name: (rng.standard_normal(shape) * 0.05).astype(np.float32)
        for name, shape in shapes.items()
    }
    p = "model.layers.0"
    return QwenLayerWeights(
        input_layernorm=np.ones(cfg.hidden_size, dtype=np.float32),
        q_proj=arr[f"{p}.self_attn.q_proj.weight"],
        q_bias=arr[f"{p}.self_attn.q_proj.bias"],
        k_proj=arr[f"{p}.self_attn.k_proj.weight"],
        k_bias=arr[f"{p}.self_attn.k_proj.bias"],
        v_proj=arr[f"{p}.self_attn.v_proj.weight"],
        v_bias=arr[f"{p}.self_attn.v_proj.bias"],
        o_proj=arr[f"{p}.self_attn.o_proj.weight"],
        post_attention_layernorm=np.ones(cfg.hidden_size, dtype=np.float32),
        gate_proj=arr[f"{p}.mlp.gate_proj.weight"],
        up_proj=arr[f"{p}.mlp.up_proj.weight"],
        down_proj=arr[f"{p}.mlp.down_proj.weight"],
    )


def write_safetensors(path, tensors):
    header, blobs, offset = {}, [], 0
    for name, arr in tensors.items():
        raw = np.asarray(arr, dtype="<f4").tobytes()
        header[name] = {
            "dtype": "F32", "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    head = json.dumps(header).encode()
    Path(path).write_bytes(struct.pack("<Q", len(head)) + head + b"".join(blobs))


class TestQwenAdapter(unittest.TestCase):
    def test_real_7b_geometry(self):
        cfg = QwenConfig()
        self.assertEqual(
            (cfg.hidden_size, cfg.num_hidden_layers, cfg.num_attention_heads,
             cfg.num_key_value_heads, cfg.head_dim, cfg.gqa_group,
             cfg.intermediate_size),
            (3584, 28, 28, 4, 128, 7, 18944),
        )
        shapes = layer_tensor_shapes(cfg, 27)
        self.assertEqual(shapes["model.layers.27.mlp.gate_proj.weight"], (18944, 3584))
        self.assertEqual(shapes["model.layers.27.self_attn.k_proj.weight"], (512, 3584))
        # One BF16 layer streams in ~0.44 GB, far below the ~15 GB model.
        self.assertLess(layer_bytes_bf16(cfg), 500_000_000)
        self.assertGreater(layer_bytes_bf16(cfg) * 28, 10_000_000_000)

    def test_config_fail_closed(self):
        with self.assertRaises(ValueError):
            QwenConfig.from_dict({"architectures": ["LlamaForCausalLM"]})
        with self.assertRaises(ValueError):
            QwenConfig(num_attention_heads=28, num_key_value_heads=5)
        cfg = QwenConfig.from_dict({"model_type": "qwen2", "hidden_size": 3584})
        self.assertEqual(cfg.hidden_size, 3584)

    def test_rms_norm_and_swiglu_formulas(self):
        x = np.array([[3.0, 4.0]], dtype=np.float32)
        out = rms_norm(x, np.ones(2, dtype=np.float32), 0.0)
        self.assertAlmostEqual(float(np.sqrt(np.mean(out ** 2))), 1.0, places=6)
        rng = np.random.default_rng(1)
        h = rng.standard_normal((3, 8)).astype(np.float32)
        gate, up, down = [rng.standard_normal(s).astype(np.float32)
                          for s in ((16, 8), (16, 8), (8, 16))]
        expected = ((h @ gate.T) / (1 + np.exp(-(h @ gate.T))) * (h @ up.T)) @ down.T
        np.testing.assert_allclose(swiglu(h, gate, up, down), expected, rtol=1e-5)
        np.testing.assert_allclose(silu(np.zeros(1)), np.zeros(1), atol=1e-7)

    def test_rope_preserves_norm_and_position0_identity(self):
        rng = np.random.default_rng(2)
        x = rng.standard_normal((4, 5, 16)).astype(np.float32)
        out = apply_rope(x, np.arange(5), 1_000_000.0)
        np.testing.assert_allclose(
            np.linalg.norm(out, axis=-1), np.linalg.norm(x, axis=-1), rtol=1e-5)
        np.testing.assert_allclose(out[:, 0], x[:, 0], atol=1e-6)

    def test_forward_layer_one_layer_smoke(self):
        rng = np.random.default_rng(3)
        x = rng.standard_normal((6, SMALL.hidden_size)).astype(np.float32)
        out = forward_layer(x, make_weights(), SMALL)
        self.assertEqual(out.shape, x.shape)
        self.assertTrue(np.all(np.isfinite(out)))
        with self.assertRaises(ValueError):
            forward_layer(np.zeros((2, 32), dtype=np.float32), make_weights(), SMALL)

    def test_mmap_streaming_touches_only_requested(self):
        shapes = layer_tensor_shapes(SMALL, 0)
        rng = np.random.default_rng(4)
        tensors = {n: rng.standard_normal(s).astype(np.float32)
                   for n, s in shapes.items()}
        tensors["model.embed_tokens.weight"] = rng.standard_normal((256, 64)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            write_safetensors(path, tensors)
            file_bytes = path.stat().st_size
            with SafetensorsMmapStore(path) as store:
                seen = 0
                for name, arr in store.iter_layer(SMALL, 0):
                    self.assertEqual(arr.shape, shapes[name])
                    seen += 1
                self.assertEqual(seen, len(shapes))
                # Embeddings never touched; peak view is one tensor.
                self.assertLess(store.stats.bytes_touched, file_bytes)
                self.assertEqual(
                    store.stats.peak_view_bytes,
                    max(int(np.prod(s)) * 4 for s in shapes.values()),
                )
                with self.assertRaises(KeyError):
                    store.get("model.layers.9.mlp.gate_proj.weight")

    def test_mmap_fail_closed_truncated(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.safetensors"
            write_safetensors(path, {"a": np.zeros((4, 4), dtype=np.float32)})
            data = path.read_bytes()[:-8]
            path.write_bytes(data)
            with self.assertRaises(ValueError):
                SafetensorsMmapStore(path)


if __name__ == "__main__":
    unittest.main()
