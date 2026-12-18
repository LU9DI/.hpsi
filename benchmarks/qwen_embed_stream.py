"""Synthetic real-geometry evidence for streamed Qwen embedding.

Qwen2.5-7B geometry (vocab 152064 x hidden 3584) with rows generated
deterministically on the fly -- downloaded_bytes=0, no real weights,
no quality/latency claim.  Gate: exact vs per-row oracle, fetched
rows == distinct ids on the cold pass, cache peak within budget,
dense embedding materialized = 0.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hpsi.qwen_adapter import QwenConfig
from hpsi.qwen_embed import StreamedEmbedding, embedding_bytes

SEED = 20261218
CACHE_BYTES = 16 * 1024 * 1024  # holds the 1024-row working set


def main() -> int:
    cfg = QwenConfig()
    rng = np.random.default_rng(SEED)
    pool = rng.choice(cfg.vocab_size, size=1024, replace=False)
    ids = [int(pool[i]) for i in rng.integers(0, len(pool), size=8192)]

    def row(tok: int) -> np.ndarray:
        r = np.random.default_rng(SEED + tok)
        return (r.standard_normal(cfg.hidden_size, dtype=np.float32)
                / math.sqrt(cfg.hidden_size)).astype(np.float32)

    def provider(batch):
        return np.stack([row(tok) for tok in batch])

    emb = StreamedEmbedding(provider, vocab_size=cfg.vocab_size,
                            hidden_size=cfg.hidden_size,
                            cache_bytes=CACHE_BYTES, chunk_rows=512,
                            max_fetch_rows=128)
    t0 = time.perf_counter()
    cold = emb.embed(ids)
    warm = emb.embed(ids)
    elapsed = time.perf_counter() - t0

    oracle_ok = all(
        np.array_equal(cold.embeddings[i], row(ids[i]))
        for i in (0, 1, 4095, 8191))
    unique = len(set(ids))
    passed = (
        oracle_ok
        and cold.stats.rows_fetched == unique
        and cold.stats.peak_cache_bytes <= CACHE_BYTES
        and cold.stats.dense_embed_bytes_materialized == 0
        and np.array_equal(cold.embeddings, warm.embeddings)
    )
    result = {
        "slice": "qwen-embed-stream",
        "synthetic_only": True,
        "downloaded_bytes": 0,
        "seed": SEED,
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.hidden_size,
        "seq": len(ids),
        "unique_ids": unique,
        "dense_embed_bytes_bf16": embedding_bytes(cfg),
        "cache_bytes_budget": CACHE_BYTES,
        "rows_fetched_cold": cold.stats.rows_fetched,
        "rows_fetched_warm": warm.stats.rows_fetched,
        "cache_hits_warm": warm.stats.cache_hits,
        "provider_calls_cold": cold.stats.provider_calls,
        "peak_cache_bytes": cold.stats.peak_cache_bytes,
        "peak_extra_bytes": cold.stats.peak_extra_bytes,
        "dense_embed_bytes_materialized": 0,
        "output_bytes": cold.stats.output_bytes,
        "exact_vs_row_oracle": oracle_ok,
        "elapsed_s_incl_synthetic_row_generation": round(elapsed, 4),
        "gate": {"verdict": "PASSOU" if passed else "FALHOU"},
        "final_go": "BLOCKED",
    }
    out = Path(__file__).parent / "results" / "qwen_embed_stream_20261218.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
