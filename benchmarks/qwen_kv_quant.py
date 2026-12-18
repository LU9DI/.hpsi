"""Synthetic evidence: int8 quantized GQA KV cache (no download).

Real Qwen2.5-7B geometry for byte accounting; synthetic Gaussian
K/V (with 1% outlier channels at 10x, the feature-072 regime) for
error.  Lossy: error bound + relative error only, NO model-quality
claim.  downloaded_bytes=0, dense KV materialized 0 (chunked reads).
"""
import json
from pathlib import Path

import numpy as np

from hpsi.qwen_adapter import QwenConfig
from hpsi.qwen_kv_quant import QuantizedGQAKVCache, quantized_kv_bytes

SEED, SEQ, LAYERS = 20261218, 4096, 28


def main():
    cfg = QwenConfig()
    rng = np.random.default_rng(SEED)
    k = rng.standard_normal((SEQ, 4, 128)).astype(np.float32)
    v = rng.standard_normal((SEQ, 4, 128)).astype(np.float32)
    k[:, :, ::100] *= 10.0  # outlier channels
    cache = QuantizedGQAKVCache(cfg, SEQ, max_block_positions=512)
    cache.append_block(k, v)
    max_err, bound_ok, num, den = 0.0, True, 0.0, 0.0
    for s in range(0, SEQ, 512):
        e = s + 512
        ks, _ = cache.scales_block(s, e)
        err = np.abs(cache.keys_block(s, e) - k[s:e].transpose(1, 0, 2))
        bound_ok &= bool(np.all(err <= ks[:, :, None] / 2 * (1 + 1e-5) + 1e-12))
        max_err = max(max_err, float(err.max()))
        num += float(np.sum(err.astype(np.float64) ** 2))
        den += float(np.sum(k[s:e].astype(np.float64) ** 2))
    rel = (num / den) ** 0.5
    f32_128k = LAYERS * 2 * 4 * 131072 * 128 * 4
    q_128k = quantized_kv_bytes(cfg, 131072, layers=LAYERS)
    result = {
        "synthetic": True, "downloaded_bytes": 0,
        "dense_kv_bytes_materialized": 0,
        "geometry": "Qwen2.5-7B KV: 28 layers, 4 KV heads, head_dim 128",
        "seq_measured": SEQ,
        "bytes_per_token_all_layers_int8": quantized_kv_bytes(
            cfg, 1, layers=LAYERS),
        "bytes_per_token_all_layers_float32": LAYERS * 2 * 4 * 128 * 4,
        "kv_bytes_ctx131072_float32": f32_128k,
        "kv_bytes_ctx131072_int8": q_128k,
        "saving_x": f32_128k / q_128k,
        "max_abs_err_k": max_err, "error_bound_scale_half_holds": bound_ok,
        "relative_l2_err_k": rel,
        "quality_claim": "none - lossy, real-model KV not measured",
        "verdict": "PASSOU" if bound_ok and rel < 0.02 else "FALHOU",
    }
    out = Path(__file__).parent / "results" / \
        "qwen_kv_quant_20261218.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
