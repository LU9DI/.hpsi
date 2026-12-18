"""Synthetic evidence for SparseLogitPenalties. No model/weights/network.

downloaded_bytes=0. Timing is local synthetic only -- no quality,
latency, or 7B claim.
"""
import json
import random
import time
from pathlib import Path

from hpsi.qwen_logit_penalties import SparseLogitPenalties


def main() -> None:
    rng = random.Random(20261218)
    vocab, tile, history_len = 151_936, 4096, 2048  # synthetic sizes
    history = [rng.randrange(20_000) for _ in range(history_len)]
    logits = [rng.uniform(-5, 5) for _ in range(vocab)]
    p = SparseLogitPenalties(
        vocab, enabled=True, repetition_penalty=1.1,
        frequency_penalty=0.1, presence_penalty=0.1,
        no_repeat_ngram_size=3, max_history_tokens=4096)
    p.observe_many(history)

    t0 = time.perf_counter()
    steps = 20
    for _ in range(steps):
        for start in range(0, vocab, tile):
            p.apply_tile(start, logits[start:start + tile])
    elapsed = time.perf_counter() - t0
    stats = p.stats()
    result = {
        "synthetic": True,
        "downloaded_bytes": 0,
        "vocab_size_synthetic": vocab,
        "tile_size": tile,
        "history_len": history_len,
        "unique_tokens": stats["unique_tokens"],
        "banned_tokens": stats["banned_tokens"],
        "dense_float32_bytes_per_step": stats["dense_float32_bytes"],
        "sparse_resident_bytes_estimate": stats["sparse_resident_bytes_estimate"],
        "touched_per_step": stats["touched_total"] // steps,
        "dense_scan_per_step": vocab,
        "local_synthetic_seconds_for_steps": round(elapsed, 4),
        "steps": steps,
        "claims": "none: no quality/latency/7B claim; synthetic only",
    }
    out = Path(__file__).parent / "results" / "qwen_logit_penalties_20261218.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
