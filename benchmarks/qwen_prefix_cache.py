"""Synthetic evidence for the prefix cache. No model, no weights,
downloaded_bytes=0. Qwen2.5-7B geometry used for byte arithmetic only.

Scenario: a fixed 2048-token system prompt + 100 requests each with a
distinct 256-token suffix, block_size=16, budget for 512 blocks.
Counts prefill tokens the caller still has to compute vs no cache.
Negative case: budget too small for the system prompt -> hits degrade
to whatever fits, measured honestly.
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hpsi.qwen_prefix_cache import PrefixCache

VOCAB = 152064
BLOCK = 16
BPB = PrefixCache.qwen25_7b_bytes_per_block(BLOCK)


def run(max_blocks, requests=100, system=2048, suffix=256, seed=20):
    rng = random.Random(seed)
    system_prompt = [rng.randrange(VOCAB) for _ in range(system)]
    cache = PrefixCache(block_size=BLOCK, bytes_per_block=BPB,
                        max_bytes=BPB * max_blocks, vocab_size=VOCAB,
                        enabled=True)
    next_id = 0
    computed = 0
    for _ in range(requests):
        prompt = system_prompt + [rng.randrange(VOCAB)
                                  for _ in range(suffix)]
        hit = cache.lookup(prompt)
        computed += len(prompt) - hit.matched_tokens
        n_blocks = len(prompt) // BLOCK
        ids = list(range(next_id, next_id + n_blocks))
        next_id += n_blocks
        try:
            res = cache.insert(prompt, ids)
            cache.release(res.block_ids)
        except ValueError:
            pass  # budget full of pinned blocks: request still served
        cache.release(hit.block_ids)
    total = requests * (system + suffix)
    return {
        "max_blocks": max_blocks,
        "budget_bytes": BPB * max_blocks,
        "requests": requests,
        "prompt_tokens_each": system + suffix,
        "prefill_tokens_without_cache": total,
        "prefill_tokens_with_cache": computed,
        "prefill_tokens_avoided": total - computed,
        "avoided_fraction": round((total - computed) / total, 4),
        "cached_blocks_end": cache.cached_blocks,
        "cached_bytes_end": cache.cached_bytes,
        "evictions": cache.evictions,
        "hits": cache.hits, "misses": cache.misses,
    }


if __name__ == "__main__":
    out = {
        "label": "synthetic; geometry arithmetic only; no quality/"
                 "latency/7B claim; downloaded_bytes=0",
        "block_size": BLOCK,
        "bytes_per_block_qwen25_7b_fp16": BPB,
        "bytes_per_token_qwen25_7b_fp16": BPB // BLOCK,
        "roomy_budget_512_blocks": run(512),
        "tight_budget_64_blocks_below_system_prompt": run(64),
    }
    dest = Path(__file__).parent / "results" / \
        "qwen_prefix_cache_20261218.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
