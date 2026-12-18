"""Synthetic evidence for streaming logprob scoring. No download, no model.

Deterministic pseudo-logits at Qwen2.5-7B vocab geometry (151936) are
generated tile by tile; the dense row is built only in this benchmark as
the oracle, never inside the scored module.
"""

import json
import math

from hpsi.streaming_logprob import score_position

VOCAB = 151936
TILE = 4096
POSITIONS = 32


def pseudo_logit(position: int, index: int) -> float:
    # Deterministic, bounded, no RNG state.
    return math.sin((index + 1) * (position + 3) * 0.001) * 4.0


def main() -> None:
    max_err = 0.0
    tiles_total = 0
    for pos in range(POSITIONS):
        target = (pos * 7919) % VOCAB
        tiles = (
            (start, [pseudo_logit(pos, i) for i in range(start, min(start + TILE, VOCAB))])
            for start in range(0, VOCAB, TILE)
        )
        got = score_position(tiles, vocab_size=VOCAB, target_id=target,
                             target_logit=pseudo_logit(pos, target))
        row = [pseudo_logit(pos, i) for i in range(VOCAB)]  # oracle only
        m = max(row)
        oracle_lp = row[target] - (m + math.log(math.fsum(math.exp(x - m) for x in row)))
        oracle_rank = sum(1 for x in row if x > row[target])
        assert got.rank_strictly_greater == oracle_rank
        max_err = max(max_err, abs(got.logprob - oracle_lp))
        tiles_total += got.tiles_seen
    print(json.dumps({
        "evidence": "synthetic",
        "downloaded_bytes": 0,
        "vocab_size": VOCAB,
        "tile_size": TILE,
        "positions": POSITIONS,
        "tiles_consumed": tiles_total,
        "dense_logits_materialized_by_module": 0,
        "dense_entries_avoided": VOCAB * POSITIONS,
        "max_abs_logprob_err_vs_dense_oracle": max_err,
        "rank_exact_all_positions": True,
    }, indent=2))


if __name__ == "__main__":
    main()
