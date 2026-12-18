"""Synthetic evidence: tiled GQA attention, dense scores = 0.

Real Qwen2.5-7B head geometry (28 Q / 4 KV / head_dim 128), synthetic
tensors, downloaded_bytes=0.  No wall-clock or quality claim; the
measured quantities are exactness vs a dense oracle at seq 512 and
peak score-tile residency vs the dense formula at longer contexts.
"""
import json
import math
from pathlib import Path

import numpy as np

from hpsi.qwen_attn_tiled import (TiledAttnStats, dense_score_bytes,
                                  tiled_gqa_attention)

rng = np.random.default_rng(20261218)
heads, kv_heads, hd, seq = 28, 4, 128, 512
f = lambda *s: rng.standard_normal(s).astype(np.float32)
q, k, v = f(heads, seq, hd), f(kv_heads, seq, hd), f(kv_heads, seq, hd)

st = TiledAttnStats()
got = tiled_gqa_attention(q, k, v, q_block=64, kv_block=64, stats=st)

group = heads // kv_heads
kk, vv = np.repeat(k, group, axis=0), np.repeat(v, group, axis=0)
scores = np.einsum("hqd,hkd->hqk", q, kk) / math.sqrt(hd)
scores = np.where(np.arange(seq)[None, None, :] > np.arange(seq)[None, :, None],
                  -np.inf, scores)
scores -= scores.max(axis=-1, keepdims=True)
p = np.exp(scores); p /= p.sum(axis=-1, keepdims=True)
want = np.einsum("hqk,hkd->hqd", p, vv)
max_err = float(np.abs(got - want).max())

result = {
    "evidence": "synthetic",
    "downloaded_bytes": 0,
    "geometry": {"q_heads": heads, "kv_heads": kv_heads, "head_dim": hd,
                 "seq_measured": seq, "q_block": 64, "kv_block": 64},
    "max_abs_err_vs_dense_oracle": max_err,
    "tiles_computed": st.tiles_computed,
    "tiles_skipped_masked": st.tiles_skipped_masked,
    "peak_score_tile_bytes": st.peak_score_tile_bytes,
    "dense_scores_bytes_materialized": st.dense_scores_bytes_materialized,
    "dense_score_bytes_formula": {
        str(s): dense_score_bytes(heads, s, s) for s in (512, 8192, 32768, 131072)
    },
    "peak_tile_bytes_independent_of_seq": st.peak_score_tile_bytes,
    "verdict": "PASSOU" if max_err < 1e-5
               and st.dense_scores_bytes_materialized == 0 else "FALHOU",
    "non_claims": ["no real-model quality claim", "no wall-clock claim",
                   "Qwen2.5-7B NOT running", "FINAL_GO BLOCKED"],
}
out = Path(__file__).parent / "results" / "qwen_attn_tiled_20261218.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
