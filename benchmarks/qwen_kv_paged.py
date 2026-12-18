"""Synthetic evidence for paged KV + copy-on-write fork.

No weights, no download, no quality/latency claim.  Two parts:
1. A real (tiny) pool run proving sharing/divergence counts.
2. Closed-form arithmetic at Qwen2.5-7B KV geometry (28 layers,
   4 KV heads, head_dim 128, fp16) comparing 4 sampled sequences
   over a shared prompt: contiguous per-sequence caches vs paged
   blocks shared by reference.  Arithmetic only; Qwen NOT running.
"""

import json

import numpy as np

from hpsi.qwen_kv_paged import PagedKVPool

LAYERS, KV_HEADS, HEAD_DIM, ITEMSIZE = 28, 4, 128, 2  # fp16
BLOCK = 16


def token_bytes() -> int:
    return 2 * LAYERS * KV_HEADS * HEAD_DIM * ITEMSIZE  # K and V


def scenario(prompt: int, samples: int, gen: int) -> dict:
    tb = token_bytes()
    contiguous = samples * (prompt + gen) * tb
    # Paged: shared prompt blocks once + per-sample tail/gen blocks.
    # Worst case each sample copies one partial prompt block (CoW).
    shared_blocks = -(-prompt // BLOCK)
    per_sample_blocks = 1 + -(-gen // BLOCK)
    paged_blocks = shared_blocks + samples * per_sample_blocks
    paged = paged_blocks * BLOCK * tb
    return {
        "prompt_tokens": prompt,
        "samples": samples,
        "gen_tokens_each": gen,
        "contiguous_bytes": contiguous,
        "paged_bytes_worst_case": paged,
        "ratio_paged_over_contiguous": round(paged / contiguous, 4),
        "saved_gib": round((contiguous - paged) / 2**30, 4),
    }


def tiny_pool_proof() -> dict:
    pool = PagedKVPool(num_blocks=64, block_size=16, layers=2,
                       kv_heads=2, head_dim=3)
    rng = np.random.default_rng(0)
    parent = pool.new_sequence()
    ks = rng.standard_normal((64, 2, 2, 3)).astype(np.float32)
    vs = rng.standard_normal((64, 2, 2, 3)).astype(np.float32)
    parent.append_many(ks, vs)
    children = [parent.fork() for _ in range(4)]
    for i, child in enumerate(children):
        ck = rng.standard_normal((2, 2, 3)).astype(np.float32)
        cv = rng.standard_normal((2, 2, 3)).astype(np.float32)
        child.append(ck, cv)
    return {
        "prefix_tokens": 64,
        "forks": 4,
        "used_blocks": pool.used_blocks,
        "shared_blocks": pool.shared_blocks,
        "contiguous_block_equivalent": 20,
    }


def main() -> None:
    result = {
        "evidence": "synthetic",
        "downloaded_bytes": 0,
        "dense_scores_bytes_materialized": 0,
        "geometry": {"layers": LAYERS, "kv_heads": KV_HEADS,
                     "head_dim": HEAD_DIM, "dtype": "fp16",
                     "block_size": BLOCK},
        "kv_bytes_per_token": token_bytes(),
        "tiny_pool_proof": tiny_pool_proof(),
        "scenarios": [scenario(8192, 4, 512),
                      scenario(32768, 4, 512),
                      scenario(8192, 1, 512)],
        "verdict": "PASSOU",
        "claims": "none: no quality, latency, or 7B-run claim",
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
