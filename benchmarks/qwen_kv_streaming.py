"""Synthetic evidence for StreamingKVWindow. No weights, no download.

Geometry mirrors Qwen2.5-7B KV shape (4 KV heads, head_dim 128,
28 layers) for byte arithmetic only; values are seeded synthetic.
No quality/latency/7B claim: eviction is lossy vs full context.
"""
import json
import pathlib

import numpy as np

from hpsi.qwen_kv_streaming import StreamingKVWindow

LAYERS = 28
KV_HEADS, HEAD_DIM = 4, 128
SINK, WINDOW = 4, 1020
TOTAL, BLOCK = 32768, 256


def main() -> None:
    rng = np.random.default_rng(20261218)
    stream_k = rng.standard_normal((TOTAL, KV_HEADS, HEAD_DIM), dtype=np.float32)
    stream_v = rng.standard_normal((TOTAL, KV_HEADS, HEAD_DIM), dtype=np.float32)
    w = StreamingKVWindow(kv_heads=KV_HEADS, head_dim=HEAD_DIM,
                          sink_tokens=SINK, window_tokens=WINDOW, enabled=True)
    for s in range(0, TOTAL, BLOCK):
        w.append(stream_k[s:s + BLOCK], stream_v[s:s + BLOCK])
    mk, mv = w.materialize()
    idx = list(range(SINK)) + list(range(TOTAL - WINDOW, TOTAL))
    exact = bool(np.array_equal(mk, stream_k[idx])
                 and np.array_equal(mv, stream_v[idx])
                 and np.array_equal(w.positions(), np.array(idx)))
    st = w.stats()
    result = {
        "label": "synthetic",
        "downloaded_bytes": 0,
        "dense_full_context_kv_materialized": 0,
        "geometry": {"kv_heads": KV_HEADS, "head_dim": HEAD_DIM,
                      "layers_formula_only": LAYERS, "sink": SINK,
                      "window": WINDOW, "total_streamed": TOTAL},
        "retained": st.retained,
        "evicted": st.evicted,
        "retained_exact_vs_oracle": exact,
        "resident_bytes_per_layer": st.resident_bytes,
        "unbounded_bytes_per_layer_at_total": st.unbounded_bytes,
        "resident_bytes_28_layers_formula": st.resident_bytes * LAYERS,
        "unbounded_bytes_28_layers_formula": st.unbounded_bytes * LAYERS,
        "verdict": "PASSOU" if exact and st.retained == SINK + WINDOW else "FALHOU",
        "non_claims": "no quality, latency, throughput or 7B claim; "
                      "eviction is lossy vs full-context attention",
    }
    out = pathlib.Path(__file__).parent / "results" / "qwen_kv_streaming_20261218.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
