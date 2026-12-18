"""Synthetic 1-layer Qwen adapter smoke. No download, no quality claim.

Reduced geometry exercises SwiGLU/RMSNorm/GQA/RoPE end to end and the
real Qwen2.5-7B config/inventory is validated arithmetically.
"""

import json

import numpy as np

from hpsi.qwen_adapter import (
    QwenConfig,
    QwenLayerWeights,
    forward_layer,
    layer_bytes_bf16,
    layer_tensor_shapes,
)


def main() -> int:
    real = QwenConfig()
    small = QwenConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, vocab_size=256,
    )
    rng = np.random.default_rng(20261217)
    shapes = layer_tensor_shapes(small, 0)
    arr = {n: (rng.standard_normal(s) * 0.05).astype(np.float32)
           for n, s in shapes.items()}
    p = "model.layers.0"
    weights = QwenLayerWeights(
        input_layernorm=np.ones(small.hidden_size, dtype=np.float32),
        q_proj=arr[f"{p}.self_attn.q_proj.weight"],
        q_bias=arr[f"{p}.self_attn.q_proj.bias"],
        k_proj=arr[f"{p}.self_attn.k_proj.weight"],
        k_bias=arr[f"{p}.self_attn.k_proj.bias"],
        v_proj=arr[f"{p}.self_attn.v_proj.weight"],
        v_bias=arr[f"{p}.self_attn.v_proj.bias"],
        o_proj=arr[f"{p}.self_attn.o_proj.weight"],
        post_attention_layernorm=np.ones(small.hidden_size, dtype=np.float32),
        gate_proj=arr[f"{p}.mlp.gate_proj.weight"],
        up_proj=arr[f"{p}.mlp.up_proj.weight"],
        down_proj=arr[f"{p}.mlp.down_proj.weight"],
    )
    x = rng.standard_normal((6, small.hidden_size)).astype(np.float32)
    out = forward_layer(x, weights, small)
    result = {
        "experiment": "qwen2.5-7b adapter synthetic 1-layer smoke",
        "synthetic": True,
        "downloaded_bytes": 0,
        "real_geometry": {
            "hidden": real.hidden_size, "layers": real.num_hidden_layers,
            "q_heads": real.num_attention_heads,
            "kv_heads": real.num_key_value_heads,
            "gqa_group": real.gqa_group,
            "intermediate": real.intermediate_size,
            "layer_bytes_bf16": layer_bytes_bf16(real),
        },
        "finite": bool(np.all(np.isfinite(out))),
        "shape_ok": out.shape == x.shape,
        "verdict": "PASSOU" if np.all(np.isfinite(out)) and out.shape == x.shape else "FALHOU",
        "final_go": "BLOCKED",
    }
    print(json.dumps(result, indent=2))
    return 0 if result["verdict"] == "PASSOU" else 1


if __name__ == "__main__":
    raise SystemExit(main())
