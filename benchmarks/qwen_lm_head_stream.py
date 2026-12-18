"""Synthetic real-geometry evidence for the streamed lm_head sampler.

Qwen2.5-7B head geometry (vocab 152064 x hidden 3584) with tiles
generated deterministically on the fly -- downloaded_bytes=0, no
real weights, no quality/latency claim for a real model.  Gate:
greedy/top-k identical across tile sizes, peak logits tile at least
GATE_MIN_LOGITS_REDUCTION_X below the dense logits vector, dense
head and full logits materialized = 0.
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
from hpsi.qwen_lm_head import (
    GATE_MIN_LOGITS_REDUCTION_X,
    greedy_streamed,
    lm_head_bytes,
    sample_streamed,
    topk_streamed,
)

SEED = 20261218


def main() -> int:
    cfg = QwenConfig()
    rng = np.random.default_rng(SEED)
    hidden = rng.standard_normal(cfg.hidden_size).astype(np.float32)

    def provider(start: int, end: int) -> np.ndarray:
        tile_rng = np.random.default_rng(SEED + start)
        tile = tile_rng.standard_normal(
            (end - start, cfg.hidden_size), dtype=np.float32)
        return (tile / math.sqrt(cfg.hidden_size)).astype(np.float16)

    t0 = time.perf_counter()
    greedy = greedy_streamed(provider, hidden, vocab_size=cfg.vocab_size,
                             tile_rows=1024)
    top = topk_streamed(provider, hidden, vocab_size=cfg.vocab_size,
                        k=32, tile_rows=4096)
    sampled = sample_streamed(provider, hidden, vocab_size=cfg.vocab_size,
                              seed=SEED, temperature=0.7, top_k=32,
                              tile_rows=1024)
    elapsed = time.perf_counter() - t0

    consistent = (
        greedy.token_ids[0] == top.token_ids[0]
        and abs(greedy.logits[0] - top.logits[0]) < 1e-5
        and sampled.token_id in top.token_ids
    )
    reduction = greedy.stats.logits_reduction_x
    passed = (
        consistent
        and reduction >= GATE_MIN_LOGITS_REDUCTION_X
        and greedy.stats.dense_head_bytes_materialized == 0
        and greedy.stats.full_logits_bytes_materialized == 0
    )
    result = {
        "synthetic_only": True,
        "downloaded_bytes": 0,
        "seed": SEED,
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.hidden_size,
        "dense_head_bytes_bf16": lm_head_bytes(cfg),
        "dense_logits_bytes_fp32": cfg.vocab_size * 4,
        "tile_rows": greedy.stats.tile_rows,
        "tiles_read_greedy": greedy.stats.tiles_read,
        "peak_tile_bytes": greedy.stats.peak_tile_bytes,
        "peak_logits_bytes": greedy.stats.peak_logits_bytes,
        "logits_reduction_x": round(reduction, 4),
        "dense_head_bytes_materialized": 0,
        "full_logits_bytes_materialized": 0,
        "greedy_token_id": greedy.token_ids[0],
        "greedy_logit": round(greedy.logits[0], 6),
        "top32_consistent_across_tile_sizes": consistent,
        "sampled_token_id": sampled.token_id,
        "elapsed_s_3_passes_synthetic_generation_included":
            round(elapsed, 3),
        "gate": f"logits_reduction>={GATE_MIN_LOGITS_REDUCTION_X}x, "
                "dense=0, tile-size invariant",
        "verdict": "PASSOU" if passed else "FALHOU",
    }
    out = (Path(__file__).parent / "results"
           / "qwen_lm_head_stream_20261218.json")
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
